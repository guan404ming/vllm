# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Utility functions for resolving device (gpu,tpu,etc) pointers."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np

from vllm.utils.math_utils import cdiv
from vllm.v1.kv_offload.base import (
    DevicePointerGroup,
    DevicePointerGroupInfo,
    DevicePointers,
)

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import (
        CanonicalKVCaches,
        GPULoadStoreSpec,
    )


def iter_pointer_groups(
    device_ptrs: DevicePointers,
    blocks_per_chunk: int,
) -> Iterator[DevicePointerGroupInfo]:
    """Iterate non-empty groups with pre-computed chunk/skip metadata."""
    dev_ptr_offset = 0
    for group_idx, (group_size, n_data_refs, block_idx) in enumerate(
        device_ptrs.groups
    ):
        if group_size == 0:
            continue
        skip = block_idx % blocks_per_chunk
        n_chunks = cdiv(group_size + skip, blocks_per_chunk)
        yield DevicePointerGroupInfo(
            group_idx=group_idx,
            group_size=group_size,
            n_data_refs=n_data_refs,
            skip=skip,
            n_chunks=n_chunks,
            dev_ptr_offset=dev_ptr_offset,
        )
        dev_ptr_offset += group_size * n_data_refs


def resolve_device_pointers(
    device_spec: GPULoadStoreSpec,
    kv_caches: CanonicalKVCaches,
) -> DevicePointers:
    """Convert logical block IDs to device memory pointers.
    GPU blocks_per_chunk is always 1, so resolution is a direct
    vectorized lookup: base_ptr + block_id * row_stride.
    """
    group_data_refs = kv_caches.group_data_refs
    groups = [
        DevicePointerGroup(len(group.block_ids), len(refs), group.block_offset)
        for group, refs in zip(device_spec.groups, group_data_refs, strict=True)
    ]
    num_copy_ops = sum(group.group_size * group.n_data_refs for group in groups)

    ptrs = np.empty(num_copy_ops, dtype=np.uint64)
    sizes = np.empty(num_copy_ops, dtype=np.uint64)

    op_idx = 0
    for group, data_refs in zip(device_spec.groups, group_data_refs):
        group_size = len(group.block_ids)
        if group_size == 0:
            continue
        group_block_ids_u64 = group.block_ids.astype(np.uint64)
        for data_ref in data_refs:
            tensor = kv_caches.tensors[data_ref.tensor_idx].tensor
            base_ptr = np.uint64(tensor.data_ptr())
            row_stride = np.uint64(tensor.stride(0))
            end_idx = op_idx + group_size
            ptrs[op_idx:end_idx] = base_ptr + group_block_ids_u64 * row_stride
            sizes[op_idx:end_idx] = data_ref.page_size_bytes
            op_idx = end_idx

    assert op_idx == num_copy_ops
    return DevicePointers(ptrs=ptrs, sizes=sizes, groups=groups)
