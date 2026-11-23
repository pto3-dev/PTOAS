// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef PTO_SUPPORT_A1_TARGET_H
#define PTO_SUPPORT_A1_TARGET_H

#include "PTO/IR/PTO.h"
#include <cstdint>
#include <optional>

namespace mlir::pto {

// These are conservative allocation budgets matching the A1 ISA profile,
// rather than the larger physical UB/L1 capacities.
struct A1MemorySpec {
    uint64_t capacityBytes;
    uint64_t alignmentBytes;
};
inline constexpr uint64_t kA1UBCapacityBytes = 128 * 1024;
inline constexpr unsigned kA1ReservedEventId = 7;

inline A1MemorySpec getA1MemorySpec(AddressSpace space)
{
    switch (space) {
        case AddressSpace::VEC:
            return {kA1UBCapacityBytes, 32};
        case AddressSpace::MAT:
            return {512 * 1024, 512};
        case AddressSpace::LEFT:
        case AddressSpace::RIGHT:
            return {64 * 1024, 512};
        case AddressSpace::ACC:
            return {256 * 1024, 512};
        default:
            return {0, 1};
    }
}

// Physical row axis for a static rank-3/4 ND partition with one non-singleton
// leading axis. Full logical bounds and terminal DMA use are validated separately.
std::optional<unsigned> getA1NDTransferRowAxis(PartitionTensorViewType partition);

// Materialize full valid shapes only when both allocation operands prove them.
void normalizeA1StaticValidShapes(ModuleOp module);
LogicalResult validateA1Capabilities(ModuleOp module);

} // namespace mlir::pto
#endif // PTO_SUPPORT_A1_TARGET_H
