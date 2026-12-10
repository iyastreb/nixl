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
#ifndef NIXL_SRC_PLUGINS_NVCOMP_PIPELINE_ENGINE_H
#define NIXL_SRC_PLUGINS_NVCOMP_PIPELINE_ENGINE_H

#include "backend/backend_engine.h"

#include <memory>

// Base class of the codec backends, which compress and decompress data. It owns the transfer
// functions of the backend. A transfer within the agent runs on the codec that the subclass
// provides through the codec*() methods.
class nixlPipelineEngine : public nixlBackendEngine {
public:
    ~nixlPipelineEngine() override;

    // Also registers the memory with the transport, if there is one.
    nixl_status_t
    registerMem(const nixlBlobDesc &mem, const nixl_mem_t &nixl_mem, nixlBackendMD *&out) override;

    nixl_status_t
    deregisterMem(nixlBackendMD *meta) override;

    nixl_status_t
    connect(const std::string &remote_agent) override;

    nixl_status_t
    disconnect(const std::string &remote_agent) override;

    nixl_status_t
    loadLocalMD(nixlBackendMD *input, nixlBackendMD *&output) override;

    nixl_status_t
    unloadMD(nixlBackendMD *input) override;

    nixl_status_t
    getPublicData(const nixlBackendMD *meta, std::string &str) const override;

    nixl_status_t
    getConnInfo(std::string &str) const override;

    nixl_status_t
    loadRemoteConnInfo(const std::string &remote_agent,
                       const std::string &remote_conn_info) override;

    nixl_status_t
    loadRemoteMD(const nixlBlobDesc &input,
                 const nixl_mem_t &nixl_mem,
                 const std::string &remote_agent,
                 nixlBackendMD *&output) override;

    nixl_status_t
    getNotifs(notif_list_t &notif_list) override;

    nixl_status_t
    genNotif(const std::string &remote_agent, const std::string &msg) const override;

    nixl_status_t
    prepXfer(const nixl_xfer_op_t &operation,
             const nixl_meta_dlist_t &local,
             const nixl_meta_dlist_t &remote,
             const std::string &remote_agent,
             nixlBackendReqH *&handle,
             const nixl_opt_b_args_t *opt_args) const override;

    nixl_status_t
    postXfer(const nixl_xfer_op_t &operation,
             const nixl_meta_dlist_t &local,
             const nixl_meta_dlist_t &remote,
             const std::string &remote_agent,
             nixlBackendReqH *&handle,
             const nixl_opt_b_args_t *opt_args) const override;

    nixl_status_t
    checkXfer(nixlBackendReqH *handle) const override;

    nixl_status_t
    releaseReqH(nixlBackendReqH *handle) const override;

    nixl_status_t
    getXferBytes(nixlBackendReqH *handle, size_t &bytes) const override;

    nixlBackendEngine *
    getTransportBackend() const override {
        return transport_;
    }

protected:
    // What a backend with a transport adds to its own capabilities.
    static constexpr nixl_backend_capability_t pipelineCapabilities =
        nixl_backend_capability_t::REMOTE | nixl_backend_capability_t::NOTIF |
        nixl_backend_capability_t::NOTIF_CALLBACK;

    nixlPipelineEngine(const nixlBackendInitParams *init_params,
                       nixl_backend_capability_t capabilities);

    // codec_mems and codec_params are the memory types and the parameters of the codec.
    void
    initPipeline(const nixlBackendInitParams &init_params,
                 const nixl_backend_t &transport,
                 const nixl_mem_list_t &codec_mems,
                 const nixl_b_params_t &codec_params);

    // The subclass calls this at the start of its destructor, because the pipeline uses the
    // codec until then.
    void
    stopPipeline() noexcept;

    // The codec of the subclass, as transfers between two local buffers: NIXL_WRITE encodes
    // local into remote, NIXL_READ decodes remote into local. The arguments and the results
    // are the same as in prepXfer(), postXfer(), checkXfer() and releaseReqH().
    virtual nixl_status_t
    codecPrepXfer(nixl_xfer_op_t operation,
                  const nixl_meta_dlist_t &local,
                  const nixl_meta_dlist_t &remote,
                  nixlBackendReqH *&handle,
                  const nixl_opt_b_args_t *opt_args) const = 0;

    virtual nixl_status_t
    codecPostXfer(nixl_xfer_op_t operation,
                  const nixl_meta_dlist_t &local,
                  const nixl_meta_dlist_t &remote,
                  nixlBackendReqH *&handle,
                  const nixl_opt_b_args_t *opt_args) const = 0;

    // On success of an encode, encoded_bytes gets the encoded size, if it is not null.
    virtual nixl_status_t
    codecCheckXfer(nixlBackendReqH *handle, size_t *encoded_bytes) const = 0;

    virtual nixl_status_t
    codecReleaseReqH(nixlBackendReqH *handle) const = 0;

private:
    class impl;

    nixlBackendEngine *transport_ = nullptr;
    std::unique_ptr<impl> impl_;
};

#endif
