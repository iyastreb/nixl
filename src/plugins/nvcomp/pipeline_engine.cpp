/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "pipeline_engine.h"

#include "storage_runtime.h"
#include "symmetric_runtime.h"
#include "transfer_helpers.h"

#include "nixl_notif.h"

#include <cuda_runtime_api.h>

#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

using namespace nixlOperations;

namespace {

// Two slot pairs for outgoing chunks and two for incoming ones.
constexpr size_t pool_bytes = payload_slot_bytes * 8;

// Host memory for the headers of stored data.
constexpr size_t headers_bytes = storage_header_slot_bytes * storage_header_slots;
constexpr size_t headers_alignment = 4096;

// The "ops" parameter of a request says which sides run the codec. Both by default: the peer
// decodes. With the other two values the data is stored encoded in the peer's memory, with a
// header, and only this agent takes part.
constexpr char ops_key[] = "ops";
constexpr std::string_view ops_symmetric = "compress,xfer,decompress";
constexpr std::string_view ops_store = "compress,xfer"; // For a write
constexpr std::string_view ops_load = "xfer,decompress"; // For a read

// A registration of this backend, with the transport's registration of the same memory.
struct memoryMD final : public nixlBackendMD {
    memoryMD(const nixlBasicDesc &desc, bool is_private, std::string peer = {})
        : nixlBackendMD(is_private),
          addr(desc.addr),
          len(desc.len),
          peer(std::move(peer)) {}

    // False for the metadata of a remote agent's memory.
    [[nodiscard]] bool
    isPrivate() const noexcept {
        return isPrivateMD;
    }

    const uintptr_t addr;
    const size_t len;
    const std::string peer; // Empty for local memory
    nixlBackendMD *transport = nullptr;
};

// The transport's registrations of the memory of one agent, by start address.
struct region {
    size_t len;
    nixlBackendMD *transport;
};

using region_map_t = std::multimap<uintptr_t, region>;

[[nodiscard]] nixlBackendMD *
findTransportMD(const region_map_t &regions, const nixlBasicDesc &desc) {
    for (auto it = regions.upper_bound(desc.addr); it != regions.begin();) {
        --it;
        if (desc.addr + desc.len <= it->first + it->second.len) {
            return it->second.transport;
        }
    }
    return nullptr;
}

void
eraseRegion(region_map_t &regions, uintptr_t addr, const nixlBackendMD *transport) {
    const auto [first, last] = regions.equal_range(addr);
    for (auto it = first; it != last; ++it) {
        if (it->second.transport == transport) {
            regions.erase(it);
            return;
        }
    }
}

// One transfer of the pipeline, on the codec or on the transport.
struct childRequest {
    childRequest(nixl_mem_t local_mem, nixl_mem_t remote_mem)
        : local(local_mem),
          remote(remote_mem) {}

    nixlBackendEngine *transport = nullptr; // Null for a codec step
    nixl_xfer_op_t op = NIXL_WRITE;
    nixl_meta_dlist_t local;
    nixl_meta_dlist_t remote;
    std::string peer;
    nixl_opt_b_args_t args;
    nixlBackendReqH *handle = nullptr;
    nixl_status_t status = NIXL_ERR_NOT_POSTED;
};

// A transfer to another agent.
struct pipelineRequest final : public nixlBackendReqH {
    symmetricRequest pipeline;
    std::unique_ptr<storageRequest> storage; // Set for stored data
    // The peer's memory of stored data: start address and the transport's metadata.
    std::vector<std::pair<uintptr_t, nixlBackendMD *>> stored;
    nixl_status_t status = NIXL_ERR_NOT_POSTED;
};

// Codec parameters of a request: key=value records separated by LF.
[[nodiscard]] std::optional<nixl_b_params_t>
parseCodecParams(std::string_view blob) {
    nixl_b_params_t params;
    while (!blob.empty()) {
        const auto end = blob.find('\n');
        const auto line = blob.substr(0, end);
        const auto equals = line.find('=');
        if (equals == std::string_view::npos ||
            !params
                 .try_emplace(std::string(line.substr(0, equals)),
                              std::string(line.substr(equals + 1)))
                 .second) {
            return std::nullopt;
        }
        if (end == std::string_view::npos) {
            break;
        }
        blob.remove_prefix(end + 1);
    }
    return params;
}

} // namespace

// The state of the pipeline for transfers to other agents. It runs the single transfers of
// the pipeline: a codec step on the codec of the owner, a payload step on the transport.
class nixlPipelineEngine::impl final : public childExecutor {
public:
    impl(nixlPipelineEngine &owner,
         nixlBackendEngine &transport,
         const nixlBackendInitParams &params,
         const nixl_mem_list_t &codec_mems,
         const nixl_b_params_t &codec_params)
        : owner_(owner),
          transport_(transport),
          registry_(*params.backendRegistry),
          name_(owner.localAgent),
          pumpTransport_(!params.enableProgTh) {
        if (!params.notifSink) {
            throw std::runtime_error("Pipeline: the agent has no notification callbacks");
        }
        // The receiver only queues, so it can start before the rest is ready.
        registration_.emplace(*params.notifSink);
        if (registration_->attach(std::make_shared<receiver>(*this)) != NIXL_SUCCESS) {
            throw std::runtime_error("Pipeline: cannot register the notification callback");
        }

        codecBackend codec{codecHandle(), codec_mems, codec_params};
        if (!validCodecRequirements(codec.params)) {
            throw std::runtime_error("Pipeline: invalid codec requirements");
        }
        codecs_.emplace(owner.getType(), std::move(codec));

        if (cudaGetDevice(&device_) != cudaSuccess) {
            throw std::runtime_error("Pipeline: cannot get the current CUDA device");
        }
        const size_t alignment = payloadAlignment(codecs_, VRAM_SEG);
        if (cudaMalloc(&pool_, pool_bytes + alignment - 1) != cudaSuccess) {
            throw std::runtime_error("Pipeline: cannot allocate the staging pool");
        }
        const auto base = reinterpret_cast<uintptr_t>(pool_);
        poolDesc_ = nixlBasicDesc(base + (alignment - base % alignment) % alignment,
                                  pool_bytes,
                                  static_cast<uint64_t>(device_));
        if (transport.registerMem(nixlBlobDesc(poolDesc_, ""), VRAM_SEG, poolMD_) != NIXL_SUCCESS) {
            cudaFree(pool_);
            throw std::runtime_error("Pipeline: cannot register the staging pool");
        }
        local_.emplace(poolDesc_.addr, region{poolDesc_.len, poolMD_});

        headers_ = std::aligned_alloc(headers_alignment, headers_bytes);
        const nixlBasicDesc headers(reinterpret_cast<uintptr_t>(headers_), headers_bytes, 0);
        if (!headers_ ||
            transport.registerMem(nixlBlobDesc(headers, ""), DRAM_SEG, headersMD_) !=
                NIXL_SUCCESS) {
            releaseBuffers();
            throw std::runtime_error("Pipeline: cannot register the storage headers");
        }
        local_.emplace(headers.addr, region{headers.len, headersMD_});

        // Only the GPU pool for the payload: the codec works on VRAM.
        const nixlBasicDesc none(0, 0, 0);
        runtime_.emplace(*this, codecs_, name_, none, poolDesc_, none);
        storage_.emplace(*this, codecs_, name_, none, poolDesc_, headers);

        // The same setting starts the progress thread of the transport.
        if (params.enableProgTh && !startThread()) {
            storage_.reset();
            runtime_.reset();
            releaseBuffers();
            throw std::runtime_error("Pipeline: cannot start the progress thread");
        }
    }

    ~impl() override {
        // Waits for running callbacks.
        registration_.reset();
        if (thread_.joinable()) {
            thread_.request_stop();
            thread_.join();
        }
        storage_.reset();
        runtime_.reset();
        releaseBuffers();
    }

    // True for a request of the pipeline, false for one of the codec.
    [[nodiscard]] static bool
    owns(const nixlBackendReqH *handle) noexcept {
        return dynamic_cast<const pipelineRequest *>(handle) != nullptr;
    }

    // The bytes that a finished request put on the wire.
    [[nodiscard]] static size_t
    wireBytes(const nixlBackendReqH *handle) noexcept {
        const auto *request = static_cast<const pipelineRequest *>(handle);
        return request->storage ? request->storage->telemetry->totalBytes :
                                  request->pipeline.telemetry->totalBytes;
    }

    nixl_status_t
    prepXfer(nixl_xfer_op_t operation,
             const nixl_meta_dlist_t &local,
             const nixl_meta_dlist_t &remote,
             const std::string &remote_agent,
             nixlBackendReqH *&handle,
             const nixl_opt_b_args_t *opt_args) {
        auto codec_params =
            parseCodecParams(opt_args ? std::string_view(opt_args->customParam) : "");
        if (!codec_params) {
            return NIXL_ERR_INVALID_PARAM;
        }
        bool stored = false;
        if (const auto ops = codec_params->find(ops_key); ops != codec_params->end()) {
            if (ops->second == ops_store || ops->second == ops_load) {
                if ((ops->second == ops_store) != (operation == NIXL_WRITE)) {
                    return NIXL_ERR_INVALID_PARAM;
                }
                stored = true;
            } else if (ops->second != ops_symmetric) {
                return NIXL_ERR_NOT_SUPPORTED;
            }
            // The rest are the parameters of the codec.
            codec_params->erase(ops);
        }

        nixl_xfer_dlist_t local_descs(local.getType());
        nixl_xfer_dlist_t remote_descs(remote.getType());
        for (int i = 0; i < local.descCount(); ++i) {
            local_descs.addDesc(nixlBasicDesc(local[i].addr, local[i].len, local[i].devId));
        }
        for (int i = 0; i < remote.descCount(); ++i) {
            remote_descs.addDesc(nixlBasicDesc(remote[i].addr, remote[i].len, remote[i].devId));
        }

        const backendSpecificCfg codec{codecHandle(), *codec_params};
        const opElement encode(compression::op_compress_lossless_t{}, codec);
        const opElement decode(compression::op_decompress_lossless_t{}, codec);
        nixl_operations_opt_args_t args;

        auto request = std::make_unique<pipelineRequest>();
        nixl_status_t status;
        const std::lock_guard lock(mutex_);
        // The agent gives the metadata of this backend if the peer registered the memory with
        // it too, otherwise the metadata of the transport. The requests count the bytes that
        // they put on the wire in their telemetry.
        if (stored) {
            request->storage = std::make_unique<storageRequest>();
            request->storage->telemetry.emplace();
            status = storage_->prepare(operation,
                                       local_descs,
                                       remote_descs,
                                       remote_agent,
                                       operation == NIXL_WRITE ? encode : decode,
                                       args,
                                       *request->storage);
            if (status == NIXL_SUCCESS) {
                // For the payload steps, which find the transport's metadata by address.
                auto &peer_regions = remote_[remote_agent];
                for (int i = 0; i < remote.descCount(); ++i) {
                    const auto *own = dynamic_cast<const memoryMD *>(remote[i].metadataP);
                    nixlBackendMD *const metadata = own ? own->transport : remote[i].metadataP;
                    peer_regions.emplace(remote[i].addr, region{remote[i].len, metadata});
                    request->stored.emplace_back(remote[i].addr, metadata);
                }
            }
        } else if (remote.descCount() > 0 && !dynamic_cast<const memoryMD *>(remote[0].metadataP)) {
            // The peer registered the memory with the transport only, so it cannot decode.
            status = NIXL_ERR_NOT_SUPPORTED;
        } else {
            args.ops = {encode, op_xfer_t{}, decode};
            request->pipeline.telemetry.emplace();
            status = runtime_->prepare(
                operation, local_descs, remote_descs, remote_agent, args, request->pipeline);
        }
        if (status == NIXL_SUCCESS) {
            handle = request.release();
        }
        return status;
    }

    nixl_status_t
    postXfer(nixlBackendReqH *handle, const nixl_opt_b_args_t *opt_args) {
        auto *request = static_cast<pipelineRequest *>(handle);
        const std::lock_guard lock(mutex_);
        if (request->status != NIXL_ERR_NOT_POSTED) {
            // The pipeline runs a request once.
            return request->status == NIXL_IN_PROG ? NIXL_ERR_REPOST_ACTIVE :
                                                     NIXL_ERR_NOT_SUPPORTED;
        }
        std::optional<nixl_blob_t> notif;
        if (opt_args && opt_args->hasNotif) {
            notif = opt_args->notifMsg;
        }
        request->status = request->storage ? storage_->start(*request->storage, notif) :
                                             runtime_->start(request->pipeline, notif);
        if (request->status == NIXL_IN_PROG) {
            active_.push_back(request);
            if (thread_.joinable()) {
                const std::lock_guard queue_lock(queueMutex_);
                requestsPosted_ = true;
                queueChanged_.notify_one();
            } else {
                progress();
            }
        }
        return request->status;
    }

    nixl_status_t
    checkXfer(nixlBackendReqH *handle) {
        const std::lock_guard lock(mutex_);
        progressOnCaller();
        return static_cast<pipelineRequest *>(handle)->status;
    }

    nixl_status_t
    releaseReqH(nixlBackendReqH *handle) {
        auto *request = static_cast<pipelineRequest *>(handle);
        const std::lock_guard lock(mutex_);
        if (request->status == NIXL_IN_PROG) {
            return NIXL_ERR_REPOST_ACTIVE;
        }
        for (const auto &[addr, metadata] : request->stored) {
            eraseRegion(remote_[request->storage->peer], addr, metadata);
        }
        delete request;
        return NIXL_SUCCESS;
    }

    // Without the progress thread, it drives the pipeline: the target of a transfer has no
    // request to poll.
    nixl_status_t
    getNotifs(notif_list_t &notif_list) {
        const std::lock_guard lock(mutex_);
        progressOnCaller();
        for (auto &notif : forwarded_) {
            notif_list.push_back(std::move(notif));
        }
        forwarded_.clear();
        return NIXL_SUCCESS;
    }

    void
    addRegion(const memoryMD &md) {
        const std::lock_guard lock(mutex_);
        regions(md).emplace(md.addr, region{md.len, md.transport});
    }

    void
    removeRegion(const memoryMD &md) {
        const std::lock_guard lock(mutex_);
        eraseRegion(regions(md), md.addr, md.transport);
    }

    nixl_status_t
    create(nixl_xfer_op_t op,
           const nixl_xfer_dlist_t &local,
           const nixl_xfer_dlist_t &remote,
           const std::string &peer,
           const nixl_opt_args_t &opts,
           void *&handle) override {
        // A codec step names its backend, a payload step does not.
        const bool codec = !opts.backends.empty();
        const region_map_t *remote_regions = nullptr;
        if (!codec) {
            const auto it = remote_.find(peer);
            if (it == remote_.end()) {
                return NIXL_ERR_NOT_FOUND;
            }
            remote_regions = &it->second;
        }
        auto request = std::make_unique<childRequest>(local.getType(), remote.getType());
        request->transport = codec ? nullptr : &transport_;
        request->op = op;
        request->peer = peer;
        for (int i = 0; i < local.descCount(); ++i) {
            // The codec does not use registrations.
            nixlBackendMD *md = codec ? nullptr : findTransportMD(local_, local[i]);
            if (!codec && !md) {
                return NIXL_ERR_NOT_FOUND;
            }
            request->local.addDesc(nixlMetaDesc(local[i].addr, local[i].len, local[i].devId, md));
        }
        for (int i = 0; i < remote.descCount(); ++i) {
            nixlBackendMD *md = codec ? nullptr : findTransportMD(*remote_regions, remote[i]);
            if (!codec && !md) {
                return NIXL_ERR_NOT_FOUND;
            }
            request->remote.addDesc(
                nixlMetaDesc(remote[i].addr, remote[i].len, remote[i].devId, md));
        }
        request->args.customParam = opts.customParam;
        if (opts.notif) {
            request->args.notifMsg = *opts.notif;
            request->args.hasNotif = true;
        }

        const auto status = codec ?
            owner_.codecPrepXfer(
                op, request->local, request->remote, request->handle, &request->args) :
            transport_.prepXfer(
                op, request->local, request->remote, peer, request->handle, &request->args);
        if (status != NIXL_SUCCESS) {
            return status;
        }
        // A post reuses the prepared parameters.
        request->args.customParam.clear();
        handle = request.release();
        return NIXL_SUCCESS;
    }

    nixl_status_t
    post(void *handle) override {
        auto *request = static_cast<childRequest *>(handle);
        request->status = request->transport ?
            request->transport->postXfer(request->op,
                                         request->local,
                                         request->remote,
                                         request->peer,
                                         request->handle,
                                         &request->args) :
            owner_.codecPostXfer(
                request->op, request->local, request->remote, request->handle, &request->args);
        return request->status;
    }

    nixl_status_t
    poll(void *handle) override {
        auto *request = static_cast<childRequest *>(handle);
        if (request->status == NIXL_IN_PROG) {
            request->status = request->transport ? request->transport->checkXfer(request->handle) :
                                                   owner_.codecCheckXfer(request->handle, nullptr);
        }
        return request->status;
    }

    nixl_status_t
    pollEncode(void *handle, size_t &encoded_bytes) override {
        auto *request = static_cast<childRequest *>(handle);
        request->status = owner_.codecCheckXfer(request->handle, &encoded_bytes);
        return request->status;
    }

    nixl_status_t
    release(void *handle) override {
        auto *request = static_cast<childRequest *>(handle);
        if (poll(handle) == NIXL_IN_PROG) {
            return NIXL_ERR_REPOST_ACTIVE;
        }
        const auto status = request->transport ? request->transport->releaseReqH(request->handle) :
                                                 owner_.codecReleaseReqH(request->handle);
        if (status == NIXL_SUCCESS) {
            delete request;
        }
        return status;
    }

    nixl_status_t
    notify(const std::string &peer, const nixl_blob_t &message) override {
        return transport_.genNotif(peer, message);
    }

private:
    // Runs in the transport's progress context: only queue the message.
    class receiver final : public nixlNotifCallback {
    public:
        explicit receiver(impl &owner) : owner_(owner) {}

        void
        received(std::string_view sender, std::string_view message) override {
            const std::lock_guard lock(owner_.queueMutex_);
            owner_.notifications_.emplace_back(sender, message);
            owner_.queueChanged_.notify_one();
        }

    private:
        impl &owner_;
    };

    // Only marks a codec step for create(). The peers agree on the codec by the type of this
    // backend.
    [[nodiscard]] nixlBackendH *
    codecHandle() noexcept {
        return reinterpret_cast<nixlBackendH *>(&owner_);
    }

    [[nodiscard]] region_map_t &
    regions(const memoryMD &md) {
        return md.isPrivate() ? local_ : remote_[md.peer];
    }

    void
    releaseBuffers() noexcept {
        if (headersMD_) {
            static_cast<void>(transport_.deregisterMem(headersMD_));
        }
        std::free(headers_);
        static_cast<void>(transport_.deregisterMem(poolMD_));
        cudaFree(pool_);
    }

    void
    progressOnCaller() {
        if (!thread_.joinable()) {
            progress();
        }
    }

    // False if the thread cannot select the device of the pool.
    [[nodiscard]] bool
    startThread() {
        std::promise<cudaError_t> device_result;
        auto ready = device_result.get_future();
        thread_ =
            std::jthread([this, result = std::move(device_result)](std::stop_token stop) mutable {
                const auto status = cudaSetDevice(device_);
                result.set_value(status);
                if (status == cudaSuccess) {
                    progressLoop(stop);
                }
            });
        return ready.get() == cudaSuccess;
    }

    // Sleeps while there is nothing to do, polls while a transfer is in progress.
    void
    progressLoop(std::stop_token stop) {
        using namespace std::chrono_literals;
        const auto has_work = [this] { return requestsPosted_ || !notifications_.empty(); };
        bool active = false;
        while (!stop.stop_requested()) {
            {
                std::unique_lock lock(queueMutex_);
                if (active) {
                    const auto deadline = std::chrono::steady_clock::now() + 5us;
                    while (!stop.stop_requested() && !has_work()) {
                        lock.unlock();
                        const bool expired = std::chrono::steady_clock::now() >= deadline;
                        lock.lock();
                        if (expired) {
                            break;
                        }
                    }
                } else {
                    queueChanged_.wait(lock, stop, has_work);
                }
                requestsPosted_ = false;
            }
            if (!stop.stop_requested()) {
                // The pass calls the transport, so it runs under the agent's lock.
                registry_.invokeLocked([this, &active] {
                    const std::lock_guard lock(mutex_);
                    active = progress();
                });
            }
        }
    }

    // One pass over the transfers of the peers and all active requests. They share the
    // staging slots, so any poll has to advance all of them. Needs mutex_. True while a
    // transfer is in progress.
    bool
    progress() {
        if (pumpTransport_) {
            // Without a progress thread of the transport, nothing else receives the control
            // messages. Other notifications go to the application through getNotifs().
            notif_list_t notifs;
            static_cast<void>(transport_.getNotifs(notifs));
            for (auto &notif : notifs) {
                forwarded_.push_back(std::move(notif));
            }
        }

        decltype(notifications_) messages;
        {
            const std::lock_guard lock(queueMutex_);
            messages.swap(notifications_);
        }
        for (const auto &[sender, message] : messages) {
            runtime_->receive(sender, message);
        }
        const bool peers_busy = runtime_->progressPeers();
        std::erase_if(active_, [this](pipelineRequest *request) {
            request->status = request->storage ? storage_->progress(*request->storage) :
                                                 runtime_->progress(request->pipeline);
            return request->status != NIXL_IN_PROG;
        });
        return peers_busy || !active_.empty();
    }

    nixlPipelineEngine &owner_; // Provides the codec
    nixlBackendEngine &transport_;
    nixlBackendRegistry &registry_;
    const std::string name_;
    const bool pumpTransport_;
    codec_map_t codecs_;
    int device_ = 0;
    void *pool_ = nullptr;
    nixlBasicDesc poolDesc_;
    nixlBackendMD *poolMD_ = nullptr; // The transport's registration of the pool
    void *headers_ = nullptr;
    nixlBackendMD *headersMD_ = nullptr;
    region_map_t local_; // The pool, the headers and the registered memory
    std::map<std::string, region_map_t> remote_; // By agent

    std::mutex mutex_; // For the regions, the runtimes and what follows
    std::optional<symmetricRuntime> runtime_;
    std::optional<storageRuntime> storage_;
    std::vector<pipelineRequest *> active_;
    notif_list_t forwarded_;

    std::mutex queueMutex_; // For what the progress thread waits for
    std::condition_variable_any queueChanged_;
    std::deque<std::pair<std::string, std::string>> notifications_;
    bool requestsPosted_ = false;
    std::jthread thread_;
    // Last, so that a failed construction stops the receiver first.
    std::optional<operationsNotifRegistration> registration_;
};

nixlPipelineEngine::nixlPipelineEngine(const nixlBackendInitParams *init_params,
                                       nixl_backend_capability_t capabilities)
    : nixlBackendEngine(init_params, capabilities) {}

nixlPipelineEngine::~nixlPipelineEngine() = default;

void
nixlPipelineEngine::stopPipeline() noexcept {
    impl_.reset();
}

void
nixlPipelineEngine::initPipeline(const nixlBackendInitParams &init_params,
                                 const nixl_backend_t &transport,
                                 const nixl_mem_list_t &codec_mems,
                                 const nixl_b_params_t &codec_params) {
    // The agent creates a backend under its lock, so the lookup is safe here.
    auto *const registry = init_params.backendRegistry;
    transport_ = registry ? registry->findBackend(transport) : nullptr;
    if (!transport_) {
        throw std::runtime_error("Pipeline: create the " + transport + " backend first");
    }
    impl_ = std::make_unique<impl>(*this, *transport_, init_params, codec_mems, codec_params);
}

nixl_status_t
nixlPipelineEngine::registerMem(const nixlBlobDesc &mem,
                                const nixl_mem_t &nixl_mem,
                                nixlBackendMD *&out) {
    auto *md = new (std::nothrow) memoryMD(mem, true);
    if (!md) {
        return NIXL_ERR_BACKEND;
    }
    if (transport_) {
        const auto status = transport_->registerMem(mem, nixl_mem, md->transport);
        if (status != NIXL_SUCCESS) {
            delete md;
            return status;
        }
        impl_->addRegion(*md);
    }
    out = md;
    return NIXL_SUCCESS;
}

nixl_status_t
nixlPipelineEngine::deregisterMem(nixlBackendMD *meta) {
    auto *md = static_cast<memoryMD *>(meta);
    nixl_status_t status = NIXL_SUCCESS;
    if (md->transport) {
        impl_->removeRegion(*md);
        status = transport_->deregisterMem(md->transport);
    }
    delete md;
    return status;
}

nixl_status_t
nixlPipelineEngine::connect(const std::string &remote_agent) {
    // The transport owns the connections to other agents.
    return (remote_agent == localAgent || transport_) ? NIXL_SUCCESS : NIXL_ERR_NOT_SUPPORTED;
}

nixl_status_t
nixlPipelineEngine::disconnect(const std::string &remote_agent) {
    return connect(remote_agent);
}

nixl_status_t
nixlPipelineEngine::loadLocalMD(nixlBackendMD *input, nixlBackendMD *&output) {
    output = input;
    return NIXL_SUCCESS;
}

nixl_status_t
nixlPipelineEngine::unloadMD(nixlBackendMD *input) {
    auto *md = static_cast<memoryMD *>(input);
    if (md->isPrivate()) {
        // Loopback metadata is an alias of the registration token.
        return NIXL_SUCCESS;
    }
    impl_->removeRegion(*md);
    const auto status = transport_->unloadMD(md->transport);
    delete md;
    return status;
}

nixl_status_t
nixlPipelineEngine::getPublicData(const nixlBackendMD *meta, std::string &str) const {
    return transport_->getPublicData(static_cast<const memoryMD *>(meta)->transport, str);
}

nixl_status_t
nixlPipelineEngine::getConnInfo(std::string &str) const {
    // The transport owns the connections, but the agent needs a non-empty string.
    str = getType();
    return NIXL_SUCCESS;
}

nixl_status_t
nixlPipelineEngine::loadRemoteConnInfo(const std::string &, const std::string &) {
    return NIXL_SUCCESS;
}

nixl_status_t
nixlPipelineEngine::loadRemoteMD(const nixlBlobDesc &input,
                                 const nixl_mem_t &nixl_mem,
                                 const std::string &remote_agent,
                                 nixlBackendMD *&output) {
    auto *md = new (std::nothrow) memoryMD(input, false, remote_agent);
    if (!md) {
        return NIXL_ERR_BACKEND;
    }
    const auto status = transport_->loadRemoteMD(input, nixl_mem, remote_agent, md->transport);
    if (status != NIXL_SUCCESS) {
        delete md;
        return status;
    }
    impl_->addRegion(*md);
    output = md;
    return NIXL_SUCCESS;
}

nixl_status_t
nixlPipelineEngine::getNotifs(notif_list_t &notif_list) {
    return impl_->getNotifs(notif_list);
}

nixl_status_t
nixlPipelineEngine::genNotif(const std::string &remote_agent, const std::string &msg) const {
    return transport_->genNotif(remote_agent, msg);
}

nixl_status_t
nixlPipelineEngine::prepXfer(const nixl_xfer_op_t &operation,
                             const nixl_meta_dlist_t &local,
                             const nixl_meta_dlist_t &remote,
                             const std::string &remote_agent,
                             nixlBackendReqH *&handle,
                             const nixl_opt_b_args_t *opt_args) const {
    // A transfer within the agent is a plain codec operation.
    if (remote_agent == localAgent) {
        return codecPrepXfer(operation, local, remote, handle, opt_args);
    }
    handle = nullptr;
    if (!impl_) {
        return NIXL_ERR_NOT_SUPPORTED;
    }
    return impl_->prepXfer(operation, local, remote, remote_agent, handle, opt_args);
}

nixl_status_t
nixlPipelineEngine::postXfer(const nixl_xfer_op_t &operation,
                             const nixl_meta_dlist_t &local,
                             const nixl_meta_dlist_t &remote,
                             const std::string &remote_agent,
                             nixlBackendReqH *&handle,
                             const nixl_opt_b_args_t *opt_args) const {
    if (remote_agent == localAgent) {
        return codecPostXfer(operation, local, remote, handle, opt_args);
    }
    return impl_->postXfer(handle, opt_args);
}

// The calls below have no remote agent, so they tell the two kinds of requests apart by type.
nixl_status_t
nixlPipelineEngine::checkXfer(nixlBackendReqH *handle) const {
    return impl::owns(handle) ? impl_->checkXfer(handle) : codecCheckXfer(handle, nullptr);
}

nixl_status_t
nixlPipelineEngine::releaseReqH(nixlBackendReqH *handle) const {
    return impl::owns(handle) ? impl_->releaseReqH(handle) : codecReleaseReqH(handle);
}

nixl_status_t
nixlPipelineEngine::getXferBytes(nixlBackendReqH *handle, size_t &bytes) const {
    if (!impl::owns(handle)) {
        return NIXL_ERR_NOT_SUPPORTED;
    }
    bytes = impl::wireBytes(handle);
    return NIXL_SUCCESS;
}
