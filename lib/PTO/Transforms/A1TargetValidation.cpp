// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "PTO/Support/A1Target.h"
#include "PTO/IR/PTOLayoutUtils.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

#include <algorithm>
#include <map>
#include <limits>
#include <numeric>

using namespace mlir;
using namespace mlir::pto;

namespace {
std::optional<int64_t> constantInt(Value value)
{
    if (!value)
        return std::nullopt;
    APInt integer;
    if (!matchPattern(value, m_ConstantInt(&integer)) || integer.getBitWidth() > 64)
        return std::nullopt;
    return integer.getSExtValue();
}

unsigned vectorElementBytes(Type element)
{
    return element.isInteger(64) ? 8 : element.isInteger(8) ? 1 : (element.isF16() || element.isBF16() ? 2 : 4);
}

struct StaticIndexRange {
    // Every possible value is in [first, last] and congruent to first modulo
    // step. Both endpoints belong to that progression (not necessarily to the
    // actual value set). A singleton has step 0; every other range has step > 0.
    int64_t first;
    int64_t last;
    int64_t step;

    bool aligned(int64_t block) const
    {
        return block > 0 && first % block == 0 && (first == last || step % block == 0);
    }
};

constexpr unsigned kIndexRangeDepth = 8;

bool isWideSignedIndex(Type type)
{
    // The A1 ABI uses signed 64-bit index values.
    return type.isIndex() || type.isInteger(64);
}

bool isLosslessSignedIndexCast(arith::IndexCastOp cast)
{
    const auto from = cast.getIn().getType();
    return (isWideSignedIndex(from) || from.isInteger(32)) &&
           isWideSignedIndex(cast.getOut().getType());
}

Value signedIndexSource(Value value)
{
    for (unsigned depth = 0; value && depth != kIndexRangeDepth; ++depth) {
        auto cast = value.getDefiningOp<arith::IndexCastOp>();
        if (!cast || !isLosslessSignedIndexCast(cast))
            break;
        value = cast.getIn();
    }
    return value;
}

bool checkedIndexAdd(int64_t left, int64_t right, int64_t& result)
{
    if ((right > 0 && left > std::numeric_limits<int64_t>::max() - right) ||
        (right < 0 && left < std::numeric_limits<int64_t>::min() - right))
        return false;
    result = left + right;
    return true;
}

// Return a nonnegative residue without taking abs(INT64_MIN).
int64_t indexResidue(int64_t value, int64_t step)
{
    const int64_t residue = value % step; // Callers establish step > 0.
    return residue < 0 ? residue + step : residue;
}

std::optional<StaticIndexRange> intersectIndexRange(StaticIndexRange range,
                                                   int64_t lower, int64_t upper)
{
    int64_t first = std::max(range.first, lower);
    int64_t last = std::min(range.last, upper);
    if (first > last)
        return std::nullopt;
    if (range.first == range.last)
        return StaticIndexRange{first, last, 0};
    if (range.step <= 0)
        return std::nullopt;

    // Snap both endpoints to the existing progression. Never compute the
    // potentially overflowing signed difference last - first or ceil division.
    const int64_t residue = indexResidue(range.first, range.step);
    int64_t advance = residue - indexResidue(first, range.step);
    if (advance < 0)
        advance += range.step;
    if (!checkedIndexAdd(first, advance, first) || first > last)
        return std::nullopt;
    int64_t retreat = indexResidue(last, range.step) - residue;
    if (retreat < 0)
        retreat += range.step;
    if (!checkedIndexAdd(last, -retreat, last) || first > last)
        return std::nullopt;
    return StaticIndexRange{first, last, first == last ? 0 : range.step};
}

void constrainSignedIndex(Value condition, Value value, int64_t& first, int64_t& last,
                          bool& hasLower, bool& hasUpper, unsigned depth = 0)
{
    if (depth > kIndexRangeDepth)
        return;
    if (auto both = condition.getDefiningOp<arith::AndIOp>()) {
        constrainSignedIndex(both.getLhs(), value, first, last, hasLower, hasUpper, depth + 1);
        constrainSignedIndex(both.getRhs(), value, first, last, hasLower, hasUpper, depth + 1);
        return;
    }
    auto comparison = condition.getDefiningOp<arith::CmpIOp>();
    if (!comparison)
        return;
    auto predicate = comparison.getPredicate();
    auto constant = constantInt(comparison.getRhs());
    if (signedIndexSource(comparison.getLhs()) != signedIndexSource(value)) {
        if (signedIndexSource(comparison.getRhs()) != signedIndexSource(value))
            return;
        constant = constantInt(comparison.getLhs());
        switch (predicate) {
        case arith::CmpIPredicate::slt: predicate = arith::CmpIPredicate::sgt; break;
        case arith::CmpIPredicate::sle: predicate = arith::CmpIPredicate::sge; break;
        case arith::CmpIPredicate::sgt: predicate = arith::CmpIPredicate::slt; break;
        case arith::CmpIPredicate::sge: predicate = arith::CmpIPredicate::sle; break;
        default: break;
        }
    }
    if (!constant)
        return;
    switch (predicate) {
    case arith::CmpIPredicate::sge:
        first = std::max(first, *constant); hasLower = true; break;
    case arith::CmpIPredicate::sgt:
        if (*constant == std::numeric_limits<int64_t>::max()) {
            first = 1; last = 0; hasLower = hasUpper = true;
        } else {
            first = std::max(first, *constant + 1); hasLower = true;
        }
        break;
    case arith::CmpIPredicate::sle:
        last = std::min(last, *constant); hasUpper = true; break;
    case arith::CmpIPredicate::slt:
        if (*constant == std::numeric_limits<int64_t>::min()) {
            first = 1; last = 0; hasLower = hasUpper = true;
        } else {
            last = std::min(last, *constant - 1); hasUpper = true;
        }
        break;
    case arith::CmpIPredicate::eq:
        first = std::max(first, *constant); last = std::min(last, *constant);
        hasLower = hasUpper = true; break;
    default: break; // Unsigned predicates and inequality do not establish bounds.
    }
}

SmallVector<Value, 8> containingThenConditions(Operation* use)
{
    SmallVector<Value, 8> conditions;
    // Count all ancestor edges, including non-if operations. A fact beyond
    // this budget is simply unavailable. No sibling, else or prior-if facts.
    Operation* child = use;
    for (unsigned depth = 0; child && child->getParentOp() && depth < kIndexRangeDepth; ++depth) {
        auto branch = dyn_cast<scf::IfOp>(child->getParentOp());
        if (branch && child->getParentRegion() == &branch.getThenRegion())
            conditions.push_back(branch.getCondition());
        child = child->getParentOp();
    }
    return conditions;
}

enum class IndexRangeProfile { FixedND, NZ, StridedND };

struct SignedIndexBounds {
    int64_t first = std::numeric_limits<int64_t>::min();
    int64_t last = std::numeric_limits<int64_t>::max();
    bool hasLower = false;
    bool hasUpper = false;
};

SignedIndexBounds guardedSignedIndexBounds(Value value, const SmallVector<Value, 8>& conditions,
                                           IndexRangeProfile profile)
{
    SignedIndexBounds bounds;
    // A signed i32 leaf is finite. This is a type fact, not algebra on i32
    // arithmetic. A lower-only guard can therefore bound a promoted slot.
    if (profile == IndexRangeProfile::StridedND && value.getType().isInteger(32)) {
        bounds.first = std::numeric_limits<int32_t>::min();
        bounds.last = std::numeric_limits<int32_t>::max();
        bounds.hasLower = bounds.hasUpper = true;
    }
    for (Value condition : conditions)
        constrainSignedIndex(condition, value, bounds.first, bounds.last,
                             bounds.hasLower, bounds.hasUpper);
    return bounds;
}

std::optional<StaticIndexRange> signedIndexRange(Value value, const SmallVector<Value, 8>& conditions,
                                               bool guarded, IndexRangeProfile profile, unsigned depth);

std::optional<StaticIndexRange> deriveSignedIndexRange(Value value,
                                                     const SmallVector<Value, 8>& conditions,
                                                     bool guarded, IndexRangeProfile profile, unsigned depth)
{
    if (auto integer = constantInt(value))
        return StaticIndexRange{*integer, *integer, 0};
    auto operandRange = [&](Value operand) {
        return signedIndexRange(operand, conditions, guarded, profile, depth + 1);
    };
    if (auto cast = value.getDefiningOp<arith::IndexCastOp>()) {
        if (!isLosslessSignedIndexCast(cast))
            return std::nullopt;
        return operandRange(cast.getIn());
    }
    // Never propagate through truncation, unsigned extension or unsigned casts.
    if (value.getDefiningOp<arith::TruncIOp>() || value.getDefiningOp<arith::ExtUIOp>() ||
        value.getDefiningOp<arith::IndexCastUIOp>())
        return std::nullopt;
    if (auto extension = value.getDefiningOp<arith::ExtSIOp>()) {
        if (!extension.getIn().getType().isInteger(32) || !value.getType().isInteger(64))
            return std::nullopt;
        return operandRange(extension.getIn());
    }
    if (auto addition = value.getDefiningOp<arith::AddIOp>()) {
        if (!isWideSignedIndex(value.getType()))
            return std::nullopt;
        auto left = operandRange(addition.getLhs());
        auto right = operandRange(addition.getRhs());
        int64_t first, last;
        if (!left || !right || !checkedIndexAdd(left->first, right->first, first) ||
            !checkedIndexAdd(left->last, right->last, last))
            return std::nullopt;
        return StaticIndexRange{first, last, first == last ? 0 : std::gcd(left->step, right->step)};
    }
    if (auto multiplication = value.getDefiningOp<arith::MulIOp>()) {
        if (!isWideSignedIndex(value.getType()))
            return std::nullopt;
        // ND view strides can be constant multiplication trees, not just
        // literal constants. Recognize singleton static expressions without
        // using branch facts to turn a dynamic factor into a constant.
        auto constantFactor = [&](Value operand) -> std::optional<int64_t> {
            if (auto integer = constantInt(operand))
                return integer;
            const SmallVector<Value, 8> noConditions;
            auto known = signedIndexRange(operand, noConditions, false, profile, depth + 1);
            if (known && known->first == known->last)
                return known->first;
            return std::nullopt;
        };
        auto factor = constantFactor(multiplication.getRhs());
        Value operand = multiplication.getLhs();
        if (!factor) {
            factor = constantFactor(multiplication.getLhs());
            operand = multiplication.getRhs();
        }
        if (!factor || *factor < 0)
            return std::nullopt;
        auto range = operandRange(operand);
        if (!range)
            return std::nullopt;
        if (*factor == 0)
            return StaticIndexRange{0, 0, 0};
        const int64_t limit = std::numeric_limits<int64_t>::max() / *factor;
        const int64_t lowerLimit = std::numeric_limits<int64_t>::min() / *factor;
        if (range->first < lowerLimit || range->last > limit || range->step > limit)
            return std::nullopt;
        return StaticIndexRange{range->first * *factor, range->last * *factor, range->step * *factor};
    }
    if (auto division = value.getDefiningOp<arith::DivSIOp>()) {
        if (!isWideSignedIndex(value.getType()))
            return std::nullopt;
        auto numerator = operandRange(division.getLhs());
        auto divisor = constantInt(division.getRhs());
        if (!numerator || numerator->first < 0 || !divisor || *divisor <= 0)
            return std::nullopt;
        if (profile == IndexRangeProfile::NZ && !numerator->aligned(*divisor))
            return std::nullopt;
        const int64_t first = numerator->first / *divisor;
        const int64_t last = numerator->last / *divisor;
        const int64_t step = numerator->aligned(*divisor) ? numerator->step / *divisor : 1;
        return StaticIndexRange{first, last, first == last ? 0 : step};
    }
    if (auto remainder = value.getDefiningOp<arith::RemSIOp>()) {
        if (!isWideSignedIndex(value.getType()))
            return std::nullopt;
        auto numerator = operandRange(remainder.getLhs());
        auto divisor = constantInt(remainder.getRhs());
        if (!divisor || *divisor <= 0)
            return std::nullopt;
        // A positive signed divisor bounds the remainder even when the
        // dividend is opaque or negative. Do not assume a nonnegative
        // remainder: callers must normalize or guard a negative index.
        if (!numerator || numerator->first < 0) {
            const int64_t limit = *divisor - 1;
            return StaticIndexRange{-limit, limit, limit == 0 ? 0 : 1};
        }
        if (numerator->aligned(*divisor))
            return StaticIndexRange{0, 0, 0};
        const bool sameQuotient = numerator->first / *divisor == numerator->last / *divisor;
        const int64_t first = sameQuotient ? numerator->first % *divisor : 0;
        const int64_t last = sameQuotient ? numerator->last % *divisor : *divisor - 1;
        return StaticIndexRange{first, last, first == last ? 0 : 1};
    }
    if (auto maximum = value.getDefiningOp<arith::MaxSIOp>()) {
        if (!isWideSignedIndex(value.getType()))
            return std::nullopt;
        auto left = operandRange(maximum.getLhs());
        auto right = operandRange(maximum.getRhs());
        if (!left || !right)
            return std::nullopt;
        if (left->first >= right->last)
            return left;
        if (right->first >= left->last)
            return right;
        return StaticIndexRange{std::max(left->first, right->first),
                                std::max(left->last, right->last), 1};
    }
    if (auto argument = dyn_cast<BlockArgument>(value)) {
        auto loop = dyn_cast<scf::ForOp>(argument.getOwner()->getParentOp());
        if (loop && value == loop.getInductionVar()) {
            if (!isWideSignedIndex(value.getType()))
                return std::nullopt;
            auto first = constantInt(loop.getLowerBound());
            auto upper = constantInt(loop.getUpperBound());
            auto step = constantInt(loop.getStep());
            if (!first || !upper || !step || *first < 0 || *upper <= *first || *step <= 0)
                return std::nullopt;
            // The product is at most upper - 1 - first. Check the final
            // increment as well: a wrapped IV is not a monotonic progression.
            const int64_t last = *first + ((*upper - 1 - *first) / *step) * *step;
            if (last > std::numeric_limits<int64_t>::max() - *step)
                return std::nullopt;
            return StaticIndexRange{*first, last, *first == last ? 0 : *step};
        }
    }
    if (!guarded)
        return std::nullopt;
    // Unknown values are opaque leaves: guards describe this SSA result only.
    // No operand reasoning, arithmetic identities or correlation is assumed.
    const auto bounds = guardedSignedIndexBounds(value, conditions, profile);
    if (!bounds.hasLower || !bounds.hasUpper || bounds.first > bounds.last)
        return std::nullopt;
    return StaticIndexRange{bounds.first, bounds.last, bounds.first == bounds.last ? 0 : 1};
}

std::optional<StaticIndexRange> signedIndexRange(Value value, const SmallVector<Value, 8>& conditions,
                                               bool guarded, IndexRangeProfile profile, unsigned depth)
{
    if (!value || depth > kIndexRangeDepth ||
        (!isWideSignedIndex(value.getType()) && !value.getType().isInteger(32)))
        return std::nullopt;
    auto range = deriveSignedIndexRange(value, conditions, guarded, profile, depth);
    if (!range || !guarded)
        return range;
    const auto bounds = guardedSignedIndexBounds(value, conditions, profile);
    return intersectIndexRange(*range, bounds.first, bounds.last);
}

std::optional<StaticIndexRange> staticIndexRange(Value value, unsigned depth = 0)
{
    const SmallVector<Value, 8> conditions;
    return signedIndexRange(value, conditions, false, IndexRangeProfile::FixedND, depth);
}

std::optional<StaticIndexRange> guardedIndexRange(Value value, Operation* use, unsigned depth = 0)
{
    if (!use)
        return std::nullopt;
    const auto conditions = containingThenConditions(use);
    return signedIndexRange(value, conditions, true, IndexRangeProfile::FixedND, depth);
}
std::optional<StaticIndexRange> staticNZIndexRange(Value value)
{
    const SmallVector<Value, 8> conditions;
    return signedIndexRange(value, conditions, false, IndexRangeProfile::NZ, 0);
}

// Strided ND uses finite metadata and conservative floor/remainder ranges;
// fixed views retain explicit scalar guard bounds; NZ additionally requires
// exact division for fractal-coordinate decomposition.
std::optional<StaticIndexRange> staticNDIndexRange(Value value)
{
    const SmallVector<Value, 8> conditions;
    return signedIndexRange(value, conditions, false, IndexRangeProfile::StridedND, 0);
}

std::optional<StaticIndexRange> guardedNDIndexRange(Value value, Operation* use)
{
    if (!use)
        return std::nullopt;
    const auto conditions = containingThenConditions(use);
    return signedIndexRange(value, conditions, true, IndexRangeProfile::StridedND, 0);
}

// A signed guard can constrain either the last included row (< extent)
// or the first excluded row (<= extent). Normalize both operand orders.
struct RowUpperBound {
    Value value;
    bool inclusive;
};

std::optional<RowUpperBound> rowUpperBound(arith::CmpIOp comparison, Value extent)
{
    using Pred = arith::CmpIPredicate;
    const auto pred = comparison.getPredicate();
    Value lhs = comparison.getLhs();
    Value rhs = comparison.getRhs();
    switch (pred) {
    case Pred::sgt:
    case Pred::sge:
        std::swap(lhs, rhs);
        break;
    case Pred::slt:
    case Pred::sle:
        break;
    default:
        return std::nullopt;
    }
    if (signedIndexSource(rhs) != signedIndexSource(extent))
        return std::nullopt;
    return RowUpperBound{signedIndexSource(lhs), pred == Pred::sle || pred == Pred::sge};
}

struct DynamicRowWindow {
    Value row;
    Value extent;
    int64_t maxRow;
    int64_t height;

    bool coveredBy(RowUpperBound bound) const
    {
        const int64_t delta = bound.inclusive ? height : height - 1;
        int64_t last;
        if (!checkedIndexAdd(maxRow, delta, last))
            return false;
        if (auto fixed = constantInt(bound.value))
            return *fixed >= last;
        if (delta == 0 && bound.value == row)
            return true;
        // The bound must use the same row SSA value without narrowing.
        auto sum = bound.value.getDefiningOp<arith::AddIOp>();
        if (!sum || !isWideSignedIndex(bound.value.getType()))
            return false;
        auto matches = [&](Value base, Value increment) {
            return signedIndexSource(base) == row && constantInt(increment) == delta;
        };
        return matches(sum.getLhs(), sum.getRhs()) || matches(sum.getRhs(), sum.getLhs());
    }

    bool guardedBy(Value condition, unsigned depth = 0) const
    {
        if (depth > kIndexRangeDepth)
            return false;
        if (auto both = condition.getDefiningOp<arith::AndIOp>())
            return guardedBy(both.getLhs(), depth + 1) || guardedBy(both.getRhs(), depth + 1);
        if (auto comparison = condition.getDefiningOp<arith::CmpIOp>()) {
            auto bound = rowUpperBound(comparison, extent);
            return bound && coveredBy(*bound);
        }
        return false;
    }
};

std::optional<StaticIndexRange> guardedDynamicRowRange(Value offset, Value extent, Operation* use,
                                                        int64_t height = 1)
{
    if (!offset || !extent || !use)
        return std::nullopt;
    Value row = offset;
    unsigned depth = 0;
    while (depth < kIndexRangeDepth) {
        auto cast = row.getDefiningOp<arith::IndexCastOp>();
        if (!cast || !isLosslessSignedIndexCast(cast))
            break;
        row = cast.getIn();
        ++depth;
    }
    // Unwrap only this exact clamp, and prove the original row nonnegative.
    if (auto clamp = row.getDefiningOp<arith::MaxSIOp>()) {
        if (!isWideSignedIndex(row.getType()))
            return std::nullopt;
        if (constantInt(clamp.getLhs()) == 0) {
            row = clamp.getRhs();
            ++depth;
        } else if (constantInt(clamp.getRhs()) == 0) {
            row = clamp.getLhs();
            ++depth;
        }
    }
    const auto conditions = containingThenConditions(use);
    auto known = signedIndexRange(row, conditions, true, IndexRangeProfile::StridedND, depth);
    if (!known || known->first < 0 || height < 1)
        return std::nullopt;
    const DynamicRowWindow window{signedIndexSource(row), extent, known->last, height};
    if (!llvm::any_of(conditions, [&](Value condition) { return window.guardedBy(condition); }))
        return std::nullopt;
    return known;
}

bool isA1RowArgMaxIndexType(TileBufType tile)
{
    const auto shape = tile.getShape();
    const auto valid = tile.getValidShape();
    const auto space = dyn_cast_or_null<AddressSpaceAttr>(tile.getMemorySpace());
    return space && space.getAddressSpace() == AddressSpace::VEC && tile.getElementType().isInteger(32) &&
           shape.size() == 2 && shape[0] == 8 && shape[1] == 1 && valid.size() == 2 &&
           valid[0] == 1 && valid[1] == 1 && tile.getBLayoutValueI32() == 1 &&
           tile.getSLayoutValueI32() == 0 && tile.getCompactModeI32() == 0;
}

// Only a dedicated, directly allocated argmax result can use an INT32 packed
// column. No DMA, reshape, integer math, writes, block arguments or escapes.
bool computeA1RowArgMaxIndexStorage(Value value)
{
    const auto tile = dyn_cast<TileBufType>(value.getType());
    if (!tile || !isA1RowArgMaxIndexType(tile) || !value.getDefiningOp<AllocTileOp>())
        return false;
    bool hasProducer = false;
    for (OpOperand& use : value.getUses()) {
        Operation* owner = use.getOwner();
        if (isa<TRowArgMaxOp>(owner) && owner->getNumOperands() == 3 && use.getOperandNumber() == 2) {
            hasProducer = true;
            continue;
        }
        if (isa<TGetValOp>(owner) && owner->getNumOperands() == 2 && use.getOperandNumber() == 0 &&
            constantInt(owner->getOperand(1)) == 0)
            continue;
        return false;
    }
    return hasProducer;
}

// Qualification only reads IR. Cache both success and failure for this
// validation invocation; each allocation's use list is inspected at most once.
using A1IndexStorageCache = llvm::DenseMap<Value, bool>;

bool isA1RowArgMaxIndexStorage(Value value, A1IndexStorageCache& cache)
{
    const auto found = cache.find(value);
    if (found != cache.end())
        return found->second;
    const bool qualified = computeA1RowArgMaxIndexStorage(value);
    cache.try_emplace(value, qualified);
    return qualified;
}

bool isA1RowArgMaxIndexUse(Operation* op, TileBufType tile, A1IndexStorageCache& cache)
{
    if (!isA1RowArgMaxIndexType(tile))
        return false;
    if (auto alloc = dyn_cast<AllocTileOp>(op))
        return isA1RowArgMaxIndexStorage(alloc.getResult(), cache);
    if (isa<TRowArgMaxOp>(op) && op->getNumOperands() == 3)
        return isA1RowArgMaxIndexStorage(op->getOperand(2), cache);
    if (isa<TGetValOp>(op) && op->getNumOperands() == 2)
        return isA1RowArgMaxIndexStorage(op->getOperand(0), cache);
    return false;
}

// Exact geometry, independent of model names or defining-op liveness.
bool isA1LongKInput(TileBufType tile) {
    const auto shape = tile.getShape();
    const auto valid = tile.getValidShape();
    const auto space = dyn_cast_or_null<AddressSpaceAttr>(tile.getMemorySpace());
    return space && (space.getAddressSpace() == AddressSpace::MAT ||
                     space.getAddressSpace() == AddressSpace::LEFT) &&
        tile.getElementType().isF16() && shape.size() == 2 && shape[0] == 16 && shape[1] == 1024 &&
        valid.size() == 2 && (valid[0] == 4 || valid[0] == 16) && valid[1] == 1024 &&
        tile.getSLayoutValueI32() == static_cast<int32_t>(SLayout::RowMajor);
}

bool isA1LongKRight(TileBufType tile) {
    const auto s = tile.getShape();
    const auto v = tile.getValidShape();
    return tile.getElementType().isF16() && s.size() == 2 && s[0] == 1024 && s[1] == 16 &&
        v == s && tile.getBLayoutValueI32() == static_cast<int32_t>(BLayout::RowMajor) &&
        tile.getSLayoutValueI32() == static_cast<int32_t>(SLayout::ColMajor);
}

bool isA1LongKRightMove(TileBufType src, TileBufType dst) {
    const auto ss = dyn_cast_or_null<AddressSpaceAttr>(src.getMemorySpace());
    const auto ds = dyn_cast_or_null<AddressSpaceAttr>(dst.getMemorySpace());
    return ss && ds && ss.getAddressSpace() == AddressSpace::MAT &&
        ds.getAddressSpace() == AddressSpace::RIGHT && isA1LongKRight(dst) &&
        src.getElementType().isF16() && src.getShape() == dst.getShape() &&
        src.getValidShape() == src.getShape() &&
        (src.getBLayoutValueI32() == static_cast<int32_t>(BLayout::RowMajor) ||
         src.getBLayoutValueI32() == static_cast<int32_t>(BLayout::ColMajor)) &&
        src.getSLayoutValueI32() == static_cast<int32_t>(SLayout::RowMajor) &&
        src.getSFractalSizeI32() == 512 && dst.getSFractalSizeI32() == 512;
}

bool isA1FullFP16TransferTile(TileBufType tile, AddressSpace memory,
                               int64_t rows, int64_t columns, BLayout block, SLayout inner)
{
    const auto space = tile ? dyn_cast_or_null<AddressSpaceAttr>(tile.getMemorySpace()) : AddressSpaceAttr{};
    return space && space.getAddressSpace() == memory && tile.getElementType().isF16() &&
        tile.getShape().size() == 2 && tile.getShape()[0] == rows && tile.getShape()[1] == columns &&
        tile.getValidShape() == tile.getShape() &&
        tile.getBLayoutValueI32() == static_cast<int32_t>(block) &&
        tile.getSLayoutValueI32() == static_cast<int32_t>(inner) && tile.getSFractalSizeI32() == 512;
}

bool isA1FP16VecMatMove(TileBufType src, TileBufType dst)
{
    const auto shape = src.getShape();
    return shape.size() == 2 && shape[1] >= 16 && shape[1] <= 128 && shape[1] % 16 == 0 &&
        isA1FullFP16TransferTile(src, AddressSpace::VEC, 16, shape[1], BLayout::RowMajor, SLayout::NoneBox) &&
        isA1FullFP16TransferTile(dst, AddressSpace::MAT, 16, shape[1], BLayout::RowMajor, SLayout::RowMajor);
}

bool isA1Int8VecMatMove(TileBufType src, TileBufType dst) {
    if (!src || !dst || !src.getElementType().isInteger(8) || src.getElementType() != dst.getElementType()) return false;
    const auto from = dyn_cast_or_null<AddressSpaceAttr>(src.getMemorySpace());
    const auto to = dyn_cast_or_null<AddressSpaceAttr>(dst.getMemorySpace());
    return from && to && from.getAddressSpace() == AddressSpace::VEC && to.getAddressSpace() == AddressSpace::MAT &&
        src.getShape() == ArrayRef<int64_t>({16,768}) && dst.getShape() == src.getShape() &&
        src.getValidShape() == src.getShape() && dst.getValidShape() == dst.getShape() &&
        src.getBLayoutValueI32() == static_cast<int32_t>(BLayout::RowMajor) &&
        src.getSLayoutValueI32() == static_cast<int32_t>(SLayout::NoneBox) &&
        dst.getBLayoutValueI32() == static_cast<int32_t>(BLayout::ColMajor) &&
        dst.getSLayoutValueI32() == static_cast<int32_t>(SLayout::RowMajor) &&
        src.getSFractalSizeI32() == 512 && dst.getSFractalSizeI32() == 512;
}

bool a1Int8TransferAllocation(Value value) {
    auto tile = dyn_cast<TileBufType>(value.getType());
    auto alloc = value.getDefiningOp<AllocTileOp>();
    const auto space = tile ? dyn_cast_or_null<AddressSpaceAttr>(tile.getMemorySpace()) : AddressSpaceAttr{};
    if (!alloc || !space || !tile.getElementType().isInteger(8)) return false;
    const auto address = constantInt(alloc.getAddr());
    const auto spec = getA1MemorySpec(space.getAddressSpace());
    return address && *address >= 0 && *address % spec.alignmentBytes == 0 &&
        12288 <= spec.capacityBytes && static_cast<uint64_t>(*address) <= spec.capacityBytes - 12288;
}

bool isA1FP16NZRightMove(TileBufType src, TileBufType dst)
{
    const auto shape = src.getShape();
    return shape.size() == 2 && shape[0] >= 16 && shape[0] <= 128 && shape[0] % 16 == 0 &&
        shape[1] >= 16 && shape[1] <= 128 && shape[1] % 16 == 0 &&
        isA1FullFP16TransferTile(src, AddressSpace::MAT, shape[0], shape[1], BLayout::ColMajor, SLayout::RowMajor) &&
        isA1FullFP16TransferTile(dst, AddressSpace::RIGHT, shape[0], shape[1], BLayout::RowMajor, SLayout::ColMajor);
}

// These full transfers have no alias/subview form. Each memory-space-specific
// allocation must resolve to its complete aligned physical storage.
bool a1FP16TransferAllocation(Value value)
{
    auto tile = dyn_cast<TileBufType>(value.getType());
    auto alloc = value.getDefiningOp<AllocTileOp>();
    const auto space = tile ? dyn_cast_or_null<AddressSpaceAttr>(tile.getMemorySpace()) : AddressSpaceAttr{};
    if (!alloc || !space || tile.getShape().size() != 2 || !tile.getElementType().isF16()) return false;
    const auto address = constantInt(alloc.getAddr());
    const auto spec = getA1MemorySpec(space.getAddressSpace());
    const uint64_t bytes = static_cast<uint64_t>(tile.getShape()[0]) * tile.getShape()[1] * 2;
    return address && *address >= 0 && *address % spec.alignmentBytes == 0 &&
        bytes <= spec.capacityBytes && static_cast<uint64_t>(*address) <= spec.capacityBytes - bytes;
}

LogicalResult validateA1LongKMatmul(Operation* op, Value lhs, Value rhs, Value dst) {
    auto l = cast<TileBufType>(lhs.getType());
    auto r = cast<TileBufType>(rhs.getType());
    auto d = cast<TileBufType>(dst.getType());
    const auto ls = l.getShape(), rs = r.getShape(), ds = d.getShape();
    if (ls.size() == 2 && rs.size() == 2 && (ls[1] == 256 || rs[0] == 256) &&
        (l.getElementType().isInteger(8) || r.getElementType().isInteger(8))) {
        if (ls[0] != 16 || ls[1] != 256 || rs[0] != 256 || rs[1] != 128 ||
            ds.size() != 2 || ds[0] != 16 || ds[1] != 128 ||
            !l.getElementType().isInteger(8) || !r.getElementType().isInteger(8) ||
            !d.getElementType().isInteger(32) || d.getValidShape()[0] != l.getValidShape()[0])
            return op->emitError("A1 K256 requires INT8 M16 N128 with INT32 Acc.");
        return success();
    }
    if (ls.size() != 2 || rs.size() != 2 || (ls[1] != 1024 && rs[0] != 1024)) return success();
    if (!isA1LongKInput(l) || !isA1LongKRight(r) || ds.size() != 2 || ds[0] != 16 || ds[1] != 16 ||
        d.getValidShape().size() != 2 ||
        !d.getElementType().isF32() || d.getValidShape()[0] != l.getValidShape()[0] ||
        d.getValidShape()[1] != 16)
        return op->emitError("A1 long-K requires FP16 M16 N16 K1024 with 4 or 16 valid M rows and FP32 Acc.");
    return success();
}

// Cached storage is separate from the existing Left/MAD K envelope.
bool isA1CachedInt8Mat(TileBufType tile, int64_t validRows)
{
    if (!tile) return false;
    const auto shape = tile.getShape(), valid = tile.getValidShape();
    const auto space = dyn_cast_or_null<AddressSpaceAttr>(tile.getMemorySpace());
    return space && space.getAddressSpace() == AddressSpace::MAT && tile.getElementType().isInteger(8) &&
           shape.size() == 2 && shape[0] == 16 && (shape[1] == 768 || shape[1] == 2048) &&
           valid.size() == 2 && valid[0] == validRows && valid[1] == shape[1] &&
           tile.getBLayoutValueI32() == static_cast<int32_t>(BLayout::ColMajor) &&
           tile.getSLayoutValueI32() == static_cast<int32_t>(SLayout::RowMajor) &&
           tile.getSFractalSizeI32() == 512 && tile.getCompactModeI32() == 0;
}

TLoadOp a1SingleRowWriter(Value view)
{
    // Constant work even for adversarial fanout; never scan all users per use.
    if (!view.hasOneUse()) return {};
    auto writer = dyn_cast<TLoadOp>(*view.getUsers().begin());
    return writer && writer.getDst() == view ? writer : TLoadOp{};
}

bool a1FullRowPartition(TLoadOp load, int64_t columns)
{
    auto partition = load.getSrc().getDefiningOp<PartitionViewOp>();
    if (!partition || partition.getSizes().size() != 2 || partition.getOffsets().size() != 2 ||
        constantInt(partition.getSizes()[0]) != 1 || constantInt(partition.getSizes()[1]) != columns)
        return false;
    auto view = partition.getSource().getDefiningOp<MakeTensorViewOp>();
    const auto type = view ? dyn_cast<TensorViewType>(view.getResult().getType()) : TensorViewType{};
    if (!view || !type || !type.getElementType().isInteger(8) || view.getShape().size() != 2 ||
        view.getStrides().size() != 2 || (view.getLayoutAttr() && view.getLayoutAttr().getLayout() != Layout::ND) ||
        (type.getLayoutAttr() && type.getLayoutAttr().getLayout() != Layout::ND)) return false;
    const auto rows = constantInt(view.getShape()[0]), cols = constantInt(view.getShape()[1]);
    const auto rowStride = constantInt(view.getStrides()[0]), colStride = constantInt(view.getStrides()[1]);
    if (!rows || !cols || *rows <= 0 || *cols < columns || *cols % 32 || rowStride != cols || colStride != 1 ||
        *rows > std::numeric_limits<int64_t>::max() / *cols) return false;
    auto row = guardedNDIndexRange(partition.getOffsets()[0], load);
    auto col = guardedNDIndexRange(partition.getOffsets()[1], load);
    return row && col && row->first >= 0 && row->last < *rows && col->first >= 0 &&
           col->last <= *cols - columns && col->aligned(32);
}

// Validation-local allocation index: two bounded walks, O(N log N), no
// repeated module scans and no persistent or mutable-global proof cache.
class A1CachedRowProof {
public:
    explicit A1CachedRowProof(ModuleOp module) : dominance(module)
    {
        module.walk<WalkOrder::PreOrder>([&](func::FuncOp function) -> WalkResult {
            function.walk<WalkOrder::PreOrder>([&](Operation* op) -> WalkResult {
                if (isa<func::FuncOp>(op) && op != function.getOperation()) return WalkResult::skip();
                owners.emplace(op, function.getOperation());
                auto alloc = dyn_cast<AllocTileOp>(op);
                auto tile = alloc ? dyn_cast<TileBufType>(alloc.getResult().getType()) : TileBufType{};
                if (!alloc || !isA1CachedInt8Mat(tile, 16)) return WalkResult::advance();
                auto address = constantInt(alloc.getAddr());
                const int64_t bytes = 16 * tile.getShape()[1];
                const auto capacity = getA1MemorySpec(AddressSpace::MAT).capacityBytes;
                if (!address || *address < 0 || *address % 512 || static_cast<uint64_t>(bytes) > capacity ||
                    static_cast<uint64_t>(*address) > capacity - bytes) return WalkResult::advance();
                auto& entry = parents[function.getOperation()][{*address, tile.getShape()[1]}];
                // Planned DPS/loop handles may name the same full physical
                // tile. Keep the first handle; rowAlias still requires it to
                // dominate the row view. A different complete type conflicts.
                if (!entry.parent) entry.parent = alloc;
                else if (entry.parent.getResult().getType() != tile) entry.ambiguous = true;
                return WalkResult::advance();
            });
            return WalkResult::skip();
        });
    }

    bool rowAlias(AllocTileOp alias)
    {
        auto tile = dyn_cast<TileBufType>(alias.getResult().getType());
        if (!isA1CachedInt8Mat(tile, 1)) return false;
        auto writer = a1SingleRowWriter(alias.getResult());
        if (!writer || !dominance.dominates(alias.getOperation(), writer.getOperation()) ||
            !a1FullRowPartition(writer, tile.getShape()[1])) return false;
        const auto address = guardedNDIndexRange(alias.getAddr(), alias);
        if (!address || address->first < 0 || !address->aligned(32)) return false;
        // A parent is 512-byte aligned and lane*32 is in[0,480]. Recover its
        // first-fractal base without any overflowing endpoint arithmetic.
        const int64_t base = address->first - address->first % 512;
        if (address->last < base || address->last - base > 480) return false;
        auto owner = owners.find(alias.getOperation());
        if (owner == owners.end()) return false;
        auto function = parents.find(owner->second);
        if (function == parents.end()) return false;
        auto found = function->second.find({base, tile.getShape()[1]});
        if (found == function->second.end() || found->second.ambiguous || !found->second.parent) return false;
        auto parent = found->second.parent;
        if (!dominance.dominates(parent.getOperation(), alias.getOperation())) return false;
        // The declared view spans M16, but only one row is transferred. Its
        // final byte is lane*32 + (K/32-1)*512 +31, inside the real parent.
        const int64_t bytes = 16 * tile.getShape()[1];
        const int64_t lastBlock = (tile.getShape()[1] / 32 - 1) * 512;
        return lastBlock + (address->last - base) <= bytes - 32;
    }

    bool subview(SubViewOp view)
    {
        auto parentType = dyn_cast<TileBufType>(view.getSource().getType());
        auto tile = dyn_cast<TileBufType>(view.getResult().getType());
        if (!isA1CachedInt8Mat(parentType, 16) || !isA1CachedInt8Mat(tile, 1) ||
            parentType.getShape() != tile.getShape() || view.getOffsets().size() != 2 ||
            !view.getSizes() || view.getSizes().size() != 2 ||
            cast<IntegerAttr>(view.getSizes()[0]).getInt() != 16 ||
            cast<IntegerAttr>(view.getSizes()[1]).getInt() != tile.getShape()[1] ||
            constantInt(view.getOffsets()[1]) != 0 || constantInt(view.getValidRow()) != 1 ||
            constantInt(view.getValidCol()) != tile.getShape()[1]) return false;
        auto writer = a1SingleRowWriter(view.getResult());
        auto lane = guardedNDIndexRange(view.getOffsets()[0], view);
        return writer && dominance.dominates(view.getOperation(), writer.getOperation()) && lane &&
               lane->first >= 0 && lane->last < 16 && a1FullRowPartition(writer, tile.getShape()[1]);
    }

    bool rowTypeAt(Operation* op, TileBufType tile)
    {
        if (!isA1CachedInt8Mat(tile, 1)) return false;
        if (auto alias = dyn_cast<AllocTileOp>(op)) return rowAlias(alias);
        if (auto view = dyn_cast<SubViewOp>(op)) return subview(view);
        if (auto load = dyn_cast<TLoadOp>(op)) {
            if (load.getDst().getType() != tile) return false;
            if (auto alias = load.getDst().getDefiningOp<AllocTileOp>()) return rowAlias(alias);
            if (auto view = load.getDst().getDefiningOp<SubViewOp>()) return subview(view);
        }
        return false;
    }

private:
    struct Parent { AllocTileOp parent; bool ambiguous = false; };
    DominanceInfo dominance;
    std::map<Operation*, Operation*> owners;
    std::map<Operation*, std::map<std::pair<int64_t, int64_t>, Parent>> parents;
};

// A contiguous INT32 row aliases ordinary UB storage; no copy/repack is added.
bool isA1VecRowStoreType(TileBufType type, int64_t rows)
{
    const auto space = type ? dyn_cast_or_null<AddressSpaceAttr>(type.getMemorySpace()) : AddressSpaceAttr{};
    return space && space.getAddressSpace() == AddressSpace::VEC && type.getElementType().isInteger(32) &&
           type.getShape().size() == 2 && type.getShape()[0] == rows && type.getShape()[1] == 16 &&
           type.getValidShape() == type.getShape() && type.getBLayoutValueI32() == 0 &&
           type.getSLayoutValueI32() == static_cast<int32_t>(SLayout::NoneBox) &&
           type.getSFractalSizeI32() == 512 && type.getCompactModeI32() == 0;
}

TStoreOp a1SingleVecRowStore(Value value)
{
    if (!value.hasOneUse()) return {};
    auto store = dyn_cast<TStoreOp>(*value.getUsers().begin());
    return store && store.getSrc() == value ? store : TStoreOp{};
}

class A1VecRowStoreProof {
public:
    explicit A1VecRowStoreProof(ModuleOp module) : dominance(module)
    {
        module.walk<WalkOrder::PreOrder>([&](func::FuncOp function) -> WalkResult {
            function.walk<WalkOrder::PreOrder>([&](Operation* op) -> WalkResult {
                if (isa<func::FuncOp>(op) && op != function.getOperation()) return WalkResult::skip();
                owners.emplace(op, function.getOperation());
                auto alloc = dyn_cast<AllocTileOp>(op);
                auto type = alloc ? dyn_cast<TileBufType>(alloc.getResult().getType()) : TileBufType{};
                auto base = alloc ? constantInt(alloc.getAddr()) : std::optional<int64_t>{};
                if (!isA1VecRowStoreType(type, 16) || !base || *base < 0 || *base % 32 ||
                    static_cast<uint64_t>(*base) > kA1UBCapacityBytes - 1024) return WalkResult::advance();
                auto& entry = parents[function.getOperation()][*base];
                if (!entry.parent) entry.parent = alloc;
                else if (entry.parent.getResult().getType() != type) entry.ambiguous = true;
                return WalkResult::advance();
            });
            return WalkResult::skip();
        });
    }

    bool subview(SubViewOp view)
    {
        auto source = dyn_cast<TileBufType>(view.getSource().getType());
        auto child = dyn_cast<TileBufType>(view.getResult().getType());
        auto parent = view.getSource().getDefiningOp<AllocTileOp>();
        if (!parent) return false;
        const auto base = constantInt(parent.getAddr());
        if (!base.has_value()) return false;
        const int64_t baseAddress = base.value();
        if (!isA1VecRowStoreType(source, 16) || !isA1VecRowStoreType(child, 1) ||
            source.getConfigAttr() != child.getConfigAttr() || baseAddress < 0 || baseAddress % 32 ||
            static_cast<uint64_t>(baseAddress) > kA1UBCapacityBytes - 1024 ||
            !dominance.dominates(parent.getOperation(), view.getOperation()) ||
            view.getOffsets().size() != 2 || !view.getSizes() || view.getSizes().size() != 2 ||
            cast<IntegerAttr>(view.getSizes()[0]).getInt() != 1 ||
            cast<IntegerAttr>(view.getSizes()[1]).getInt() != 16 || constantInt(view.getOffsets()[1]) != 0 ||
            (view.getValidRow() && constantInt(view.getValidRow()) != 1) ||
            (view.getValidCol() && constantInt(view.getValidCol()) != 16)) return false;
        auto lane = guardedNDIndexRange(view.getOffsets()[0], view);
        auto store = a1SingleVecRowStore(view.getResult());
        return lane && lane->first >= 0 && lane->last < 16 && store &&
               dominance.dominates(view.getOperation(), store.getOperation());
    }

    bool rowAlias(AllocTileOp alias)
    {
        auto child = dyn_cast<TileBufType>(alias.getResult().getType());
        auto store = a1SingleVecRowStore(alias.getResult());
        // The shared slice emitter can leave an unused descriptor declaration.
        // It transfers no data, but still needs the complete parent/address
        // proof below. Every used row handle must retain one direct TSTORE.
        const bool unused = alias.getResult().use_empty();
        if (!isA1VecRowStoreType(child, 1) ||
            (!unused && (!store || !dominance.dominates(alias.getOperation(), store.getOperation())))) return false;
        auto address = guardedNDIndexRange(alias.getAddr(), alias);
        if (!address || address->first < 0 || address->last < address->first) return false;
        auto owner = owners.find(alias.getOperation());
        if (owner == owners.end()) return false;
        auto function = parents.find(owner->second);
        if (function == parents.end()) return false;
        // One predecessor lookup, never a per-alias scan of allocations. An
        // overlapping nearer parent can cause a conservative rejection only.
        auto found = function->second.upper_bound(address->first);
        if (found == function->second.begin()) return false;
        --found;
        const int64_t base = found->first;
        auto parent = found->second.parent;
        if (found->second.ambiguous || !parent ||
            !dominance.dominates(parent.getOperation(), alias.getOperation()) ||
            cast<TileBufType>(parent.getResult().getType()).getConfigAttr() != child.getConfigAttr()) return false;
        // Parent base need only be32B aligned. Relative lanes are64B aligned;
        // subtract before checking endpoints to avoid overflowing base+1024.
        return address->last >= base && address->last - base <= 960 &&
               (address->first - base) % 64 == 0 && address->step % 64 == 0;
    }

private:
    struct Parent { AllocTileOp parent; bool ambiguous = false; };
    DominanceInfo dominance;
    std::map<Operation*, Operation*> owners;
    std::map<Operation*, std::map<int64_t, Parent>> parents;
};

// A1 raw INT32 NZ storage is an explicit intermediate, never ordinary ND Vec.
bool isA1RawWideNZ(TileBufType tile, AddressSpace location)
{
    const auto space = tile ? dyn_cast_or_null<AddressSpaceAttr>(tile.getMemorySpace()) : AddressSpaceAttr{};
    if (!space || space.getAddressSpace() != location ||
        (!tile.getElementType().isInteger(32) && !tile.getElementType().isF32()) ||
        tile.getShape().size() != 2 || tile.getShape()[0] != 16) return false;
    const int64_t columns = tile.getShape()[1];
    const int64_t limit = tile.getElementType().isF32() ? 128 : 512;
    return columns >= 16 && (columns <= limit || (location == AddressSpace::ACC && tile.getElementType().isInteger(32) && columns == 768)) && columns % 16 == 0 &&
           tile.getValidShape() == tile.getShape() &&
           tile.getBLayoutValueI32() == static_cast<int32_t>(BLayout::ColMajor) &&
           tile.getSLayoutValueI32() == static_cast<int32_t>(SLayout::RowMajor) &&
           tile.getSFractalSizeI32() == 1024 && tile.getCompactModeI32() == 0;
}

bool isA1RawWideRow(TileBufType tile, int64_t columns, Type elementType)
{
    const auto space = tile ? dyn_cast_or_null<AddressSpaceAttr>(tile.getMemorySpace()) : AddressSpaceAttr{};
    const bool rows = tile && tile.getShape().size() == 2 && (elementType.isF32()
        ? tile.getShape()[0] >= 1 && tile.getShape()[0] <= 16 : tile.getShape()[0] == 1);
    return space && space.getAddressSpace() == AddressSpace::VEC && tile.getElementType() == elementType &&
           rows && tile.getShape()[1] == columns &&
           tile.getValidShape() == tile.getShape() && tile.getBLayoutValueI32() == 0 &&
           tile.getSLayoutValueI32() == static_cast<int32_t>(SLayout::NoneBox) &&
           tile.getSFractalSizeI32() == 512 && tile.getCompactModeI32() == 0;
}


// FP16 dequantized NZ storage has512B fractals; raw I32 uses1024B.
bool isA1ChannelWideNZ(TileBufType tile)
{
    const auto space = tile ? dyn_cast_or_null<AddressSpaceAttr>(tile.getMemorySpace()) : AddressSpaceAttr{};
    if (!space || space.getAddressSpace() != AddressSpace::VEC || !tile.getElementType().isF16() ||
        tile.getShape().size() != 2 || tile.getShape()[0] != 16) return false;
    const int64_t columns = tile.getShape()[1];
    return columns >= 16 && (columns <= 512 || columns == 768) && columns % 16 == 0 &&
           tile.getValidShape() == tile.getShape() && tile.getBLayoutValueI32() == 1 &&
           tile.getSLayoutValueI32() == 1 && tile.getSFractalSizeI32() == 512 && tile.getCompactModeI32() == 0;
}

bool isA1ChannelWideRow(TileBufType tile, int64_t columns)
{
    const auto space = tile ? dyn_cast_or_null<AddressSpaceAttr>(tile.getMemorySpace()) : AddressSpaceAttr{};
    return space && space.getAddressSpace() == AddressSpace::VEC && tile.getElementType().isF16() &&
           tile.getShape().size() == 2 && tile.getShape()[0] == 1 && tile.getShape()[1] == columns &&
           tile.getValidShape() == tile.getShape() && tile.getBLayoutValueI32() == 0 &&
           tile.getSLayoutValueI32() == 0 && tile.getSFractalSizeI32() == 512 && tile.getCompactModeI32() == 0;
}

bool isA1ChannelScaleAlias(TReshapeOp view)
{
    if (!view) return false;
    auto source = dyn_cast<TileBufType>(view.getSrc().getType());
    auto target = dyn_cast<TileBufType>(view.getResult().getType());
    if (!source || !target || !source.getElementType().isInteger(32) || !target.getElementType().isInteger(64) ||
        source.getShape().size() != 2 || target.getShape().size() != 2 ||
        source.getShape()[0] != 1 || target.getShape()[0] != 1) return false;
    const int64_t columns = target.getShape()[1];
    auto ndFull = [](TileBufType tile) {
        auto space = dyn_cast_or_null<AddressSpaceAttr>(tile.getMemorySpace());
        return space && space.getAddressSpace() == AddressSpace::VEC &&
               tile.getShape() == tile.getValidShape() && tile.getBLayoutValueI32() == 0 &&
               tile.getSLayoutValueI32() == 0 && tile.getSFractalSizeI32() == 512 && tile.getCompactModeI32() == 0;
    };
    return columns >= 16 && (columns <= 512 || columns == 768) && columns % 16 == 0 &&
           source.getShape()[1] == 2 * columns && ndFull(source) && ndFull(target);
}

// Bounded one-edge alias: never scan or recursively walk all aliases per use.
std::optional<int64_t> a1ChannelScaleAddress(Value scale)
{
    if (auto view = scale.getDefiningOp<TReshapeOp>()) {
        if (!isA1ChannelScaleAlias(view)) return std::nullopt;
        scale = view.getSrc();
    }
    auto alloc = scale.getDefiningOp<AllocTileOp>();
    if (!alloc) return std::nullopt;
    return constantInt(alloc.getAddr());
}

bool a1RawWideRowBuffersDisjoint(Value source, Value target)
{
    auto src = source.getDefiningOp<AllocTileOp>();
    auto dst = target.getDefiningOp<AllocTileOp>();
    if (!src || !dst) return false;
    auto first = constantInt(src.getAddr());
    auto second = constantInt(dst.getAddr());
    if (!first || !second || *first < 0 || *second < 0) return false;
    const int64_t columns = cast<TileBufType>(source.getType()).getShape()[1];
    // Caller proves aligned16<=N<=512 or N==768, so these sizes and nonnegative differences fit.
    const int64_t bytes = vectorElementBytes(cast<TileBufType>(source.getType()).getElementType());
    return *first <= *second ? *second - *first >= 16 * columns * bytes
                             : *first - *second >= cast<TileBufType>(target.getType()).getShape()[0] * columns * bytes;
}

// Only the new FP32 profile needs producer qualification: keep the historical
// negative for a bare unused FP32 NZ allocation. Cache each use-list once.
class A1FP32RawWritebackProof {
public:
    explicit A1FP32RawWritebackProof(ModuleOp module) : dominance(module) {}

    Operation* writer(Value value)
    {
        if (auto found = writers.find(value); found != writers.end()) return found->second;
        Operation* result = nullptr;
        auto alloc = value.getDefiningOp<AllocTileOp>();
        auto type = dyn_cast<TileBufType>(value.getType());
        if (alloc && isA1RawWideNZ(type, AddressSpace::VEC) && type.getElementType().isF32()) {
            unsigned count = 0;
            for (Operation* user : value.getUsers()) {
                auto move = dyn_cast<TMovOp>(user);
                if (!move || move.getDst() != value) continue;
                ++count;
                const auto source = dyn_cast<TileBufType>(move.getSrc().getType());
                if (count == 1 && move.getSrc().getDefiningOp<AllocTileOp>() &&
                    isA1RawWideNZ(source, AddressSpace::ACC) && source.getElementType() == type.getElementType() &&
                    source.getShape() == type.getShape() && source.getConfigAttr() == type.getConfigAttr() &&
                    move.getAccToVecModeAttr() && move.getAccToVecModeAttr().getValue() == AccToVecMode::SingleModeVec0 &&
                    !move.getFp() && !move.getPreQuantScalar() && !move.getGrpAxisAttr() && !move.getNumResults() &&
                    move.getReluPreMode() == ReluPreMode::NoRelu)
                    result = user;
            }
            if (count != 1) result = nullptr;
        }
        writers.try_emplace(value, result);
        return result;
    }

    bool writtenBefore(Value value, Operation* operation)
    {
        Operation* producer = writer(value);
        return producer && dominance.dominates(producer, operation);
    }

private:
    DominanceInfo dominance;
    llvm::DenseMap<Value, Operation*> writers;
};

// Insert before validateTile in the A1 target's anonymous namespace.
bool a1MaskFillND(TileBufType tile, bool full = true)
{
    if (!tile) return false;
    const auto shape = tile.getShape();
    const auto valid = tile.getValidShape();
    const auto space = dyn_cast_or_null<AddressSpaceAttr>(tile.getMemorySpace());
    return space && space.getAddressSpace() == AddressSpace::VEC && shape.size() == 2 &&
           shape[0] >= 1 && shape[0] <= 16 && shape[1] >= 1 && shape[1] <= 128 &&
           valid.size() == 2 && valid[0] == shape[0] && (!full || valid[1] == shape[1]) &&
           tile.getBLayoutValueI32() == 0 && tile.getSLayoutValueI32() == 0 &&
           tile.getSFractalSizeI32() == 512 && tile.getCompactModeI32() == 0;
}

bool a1MaskFillData(TileBufType tile)
{
    return a1MaskFillND(tile) && tile.getElementType().isF32() &&
           (tile.getShape()[1] == 64 || tile.getShape()[1] == 128);
}

bool a1MaskFillPacked(TileBufType tile)
{
    const auto element = tile ? dyn_cast<IntegerType>(tile.getElementType()) : IntegerType{};
    return a1MaskFillND(tile, false) && element && element.isUnsigned() && element.getWidth() == 8 &&
           tile.getShape()[1] == 32 && (tile.getValidShape()[1] == 8 || tile.getValidShape()[1] == 16);
}

struct A1MaskFillSpan {
    int64_t address;
    int64_t bytes;
    bool overlaps(const A1MaskFillSpan& other) const
    {
        // Both ends are already bounded by128KiB; addition cannot overflow.
        return address < other.address + other.bytes && other.address < address + bytes;
    }
};

std::optional<A1MaskFillSpan> a1MaskFillSpan(Value value)
{
    const auto tile = dyn_cast<TileBufType>(value.getType());
    if (!a1MaskFillND(tile, false)) return std::nullopt;
    auto allocation = value.getDefiningOp<AllocTileOp>();
    if (!allocation) return std::nullopt;
    const auto address = constantInt(allocation.getAddr());
    // Shape is bounded before either product; no endpoint overflow.
    const int64_t bytes = tile.getShape()[0] * tile.getShape()[1] * vectorElementBytes(tile.getElementType());
    if (!address || *address < 0 || *address % 32 || *address > static_cast<int64_t>(kA1UBCapacityBytes) - bytes)
        return std::nullopt;
    return A1MaskFillSpan{*address, bytes};
}

// Inspect each mask SSA use exactly once per validation invocation. No global
// state and no use-list scan from each TSEL. Fanout stays O(operations+uses).
class A1MaskFillProof {
    llvm::DenseMap<Value, bool> masks;
public:
    explicit A1MaskFillProof(ModuleOp module)
    {
        module.walk([&](AllocTileOp allocation) {
            const Value value = allocation.getResult();
            if (!a1MaskFillPacked(dyn_cast<TileBufType>(value.getType()))) return;
            bool valid = a1MaskFillSpan(value).has_value();
            unsigned producers = 0;
            Operation* producer = nullptr;
            llvm::SmallVector<Operation*> consumers;
            for (OpOperand& use : value.getUses()) {
                if (auto compare = dyn_cast<TCmpSOp>(use.getOwner())) {
                    valid &= compare.getDst() == value && use.getOperandNumber() == 2;
                    ++producers;
                    producer = compare.getOperation();
                } else if (auto select = dyn_cast<TSelOp>(use.getOwner())) {
                    valid &= select.getMask() == value && use.getOperandNumber() == 0;
                    consumers.push_back(select.getOperation());
                } else {
                    valid = false;
                }
            }
            for (Operation* consumer : consumers)
                // Initial profile requires one basic-block-local producer.
                // MLIR block order is cached; no repeated ancestor/function walk.
                valid &= producer && producer->getBlock() == consumer->getBlock() &&
                         producer->isBeforeInBlock(consumer);
            masks.try_emplace(value, valid && producers == 1);
        });
    }

    bool admits(Operation* op, TileBufType type) const
    {
        if (!a1MaskFillPacked(type) || !isa<AllocTileOp, TCmpSOp, TSelOp>(op)) return false;
        bool found = false;
        auto check = [&](Value value) {
            if (value.getType() != type) return true;
            found = true;
            const auto it = masks.find(value);
            return it != masks.end() && it->second;
        };
        for (Value value : op->getOperands()) if (!check(value)) return false;
        for (Value value : op->getResults()) if (!check(value)) return false;
        return found;
    }
};

LogicalResult validateA1MaskFillOperation(Operation* op)
{
    const auto fail = [&](StringRef message) { return op->emitError(message); };
    if (auto compare = dyn_cast<TCmpSOp>(op)) {
        const auto source = dyn_cast<TileBufType>(compare.getSrc().getType());
        const auto mask = dyn_cast<TileBufType>(compare.getDst().getType());
        if (!a1MaskFillData(source) || !a1MaskFillPacked(mask) || !compare.getScalar().getType().isF32() ||
            source.getShape()[0] != mask.getShape()[0] || source.getShape()[1] != mask.getValidShape()[1] * 8)
            return fail("A1 cmps requires full FP32 Mx64/128 and packed UINT8 Mx32 with valid Mx(N/8).");
        const auto srcSpan = a1MaskFillSpan(compare.getSrc()), dstSpan = a1MaskFillSpan(compare.getDst());
        if (!srcSpan || !dstSpan || srcSpan->overlaps(*dstSpan))
            return fail("A1 cmps requires disjoint static aligned bounded source and mask allocations.");
    }
    if (auto select = dyn_cast<TSelOp>(op)) {
        const auto first = dyn_cast<TileBufType>(select.getSrc0().getType());
        const auto second = dyn_cast<TileBufType>(select.getSrc1().getType());
        const auto result = dyn_cast<TileBufType>(select.getDst().getType());
        const auto mask = dyn_cast<TileBufType>(select.getMask().getType());
        const auto scratch = select.getTmp() ? dyn_cast<TileBufType>(select.getTmp().getType()) : TileBufType{};
        if (!a1MaskFillData(first) || !a1MaskFillData(second) || !a1MaskFillData(result) ||
            first.getShape() != second.getShape() || first.getShape() != result.getShape() ||
            !a1MaskFillPacked(mask) || first.getShape()[0] != mask.getShape()[0] ||
            first.getShape()[1] != mask.getValidShape()[1] * 8 || !a1MaskFillND(scratch) ||
            !scratch.getElementType().isSignlessInteger(32) || scratch.getShape()[0] != 1 || scratch.getShape()[1] != 16)
            return fail("A1 sel requires matching full FP32 data, packed UINT8 mask and full INT32 Vec1x16 scratch.");
        const auto a = a1MaskFillSpan(select.getSrc0()), b = a1MaskFillSpan(select.getSrc1()),
                   d = a1MaskFillSpan(select.getDst()), m = a1MaskFillSpan(select.getMask()), t = a1MaskFillSpan(select.getTmp());
        if (!a || !b || !d || !m || !t)
            return fail("A1 sel requires static aligned bounded allocations.");
        if (m->overlaps(*a) || m->overlaps(*b) || m->overlaps(*d) || m->overlaps(*t) ||
            t->overlaps(*a) || t->overlaps(*b) || t->overlaps(*d) ||
            (d->overlaps(*a) && d->address != a->address) || (d->overlaps(*b) && d->address != b->address))
            return fail("A1 sel requires disjoint mask/scratch and only exact-base output/data overlap.");
    }
    if (auto fill = dyn_cast<TFillPadOp>(op)) {
        const auto source = dyn_cast<TileBufType>(fill.getSrc().getType());
        const auto result = dyn_cast<TileBufType>(fill.getDst().getType());
        if (!a1MaskFillND(source) || !a1MaskFillND(result) ||
            (!source.getElementType().isF32() && !source.getElementType().isF16()) ||
            source.getElementType() != result.getElementType() ||
            result.getPadValueI32() != static_cast<int32_t>(PadValue::Zero) ||
            source.getShape()[0] > result.getShape()[0] || source.getShape()[1] > result.getShape()[1] ||
            source.getShape() == result.getShape() ||
            source.getShape()[1] % (32 / vectorElementBytes(source.getElementType())) ||
            result.getShape()[1] % (32 / vectorElementBytes(result.getElementType())))
            return fail("A1 fillpad requires full aligned FP16/FP32 ND Vec zero expansion within16x128.");
        const auto src = a1MaskFillSpan(fill.getSrc()), dst = a1MaskFillSpan(fill.getDst());
        if (!src || !dst || src->overlaps(*dst))
            return fail("A1 fillpad expansion requires disjoint static aligned bounded allocations.");
    }
    return success();
}

// Physical layout predicate only. Runtime row bounds and descriptor ownership
// belong to A1MatZeroTailProof; this does not relax ordinary Mat validity.
bool isA1MatZeroTailStorage(TileBufType tile)
{
    const auto space = tile ? dyn_cast_or_null<AddressSpaceAttr>(tile.getMemorySpace()) : AddressSpaceAttr{};
    return space && space.getAddressSpace() == AddressSpace::MAT && tile.getElementType().isF16() &&
        tile.getShape().size() == 2 && (tile.getShape()[0] == 64 || tile.getShape()[0] == 128) && tile.getShape()[1] == 128 &&
        tile.getBLayoutValueI32() == static_cast<int32_t>(BLayout::ColMajor) &&
        tile.getSLayoutValueI32() == static_cast<int32_t>(SLayout::RowMajor) &&
        tile.getSFractalSizeI32() == 512 && tile.getCompactModeI32() == 0;
}

class A1MatZeroTailProof {
public:
    explicit A1MatZeroTailProof(ModuleOp module)
    {
        // Pick a conservative canonical full descriptor per block/address.
        // Identical physical aliases do not cause a per-use candidate search.
        module.walk([&](func::FuncOp function) {
          // One function walk, including nested control flow but excluding
          // nested function definitions. Only Mat-tail users gain this rule.
          bool matFill = false;
          Operation* firstCall = nullptr;
          function.walk<WalkOrder::PreOrder>([&](Operation* op) -> WalkResult {
            if (isa<func::FuncOp>(op) && op != function.getOperation()) return WalkResult::skip();
            if (auto fill = dyn_cast<TFillPadOp>(op)) {
              if (isA1MatZeroTailStorage(dyn_cast<TileBufType>(fill.getSrc().getType()))) matFill = true;
            }
            if (!firstCall && isa<CallOpInterface>(op)) firstCall = op;
            return WalkResult::advance();
          });
          if (matFill && firstCall) {
            if (!unprovedCall) unprovedCall = firstCall;
            return;
          }
          llvm::DenseMap<Block*, std::map<std::pair<int64_t, int64_t>, Value>> parents;
          function.walk([&](AllocTileOp alloc) {
            auto type = dyn_cast<TileBufType>(alloc.getResult().getType());
            if (!isA1MatZeroTailStorage(type) || type.getValidShape() != type.getShape() ||
                type.getPadValueI32() != static_cast<int32_t>(PadValue::Null)) return;
            const int64_t address = constantInt(alloc.getAddr()).value_or(-1);
            const auto spec = getA1MemorySpec(AddressSpace::MAT);
            if (address < 0 || address % spec.alignmentBytes ||
                static_cast<uint64_t>(address) > spec.capacityBytes - type.getShape()[0] * 128 * sizeof(uint16_t)) return;
            parents[alloc->getBlock()].try_emplace(std::make_pair(address, type.getShape()[0]), alloc.getResult());
          });
          const auto scratch = safeScratch(function);
          function.walk([&](AllocTileOp alloc) { qualify(alloc, parents, scratch); });
        });
    }

    LogicalResult validateCallFreedom() const {
        if (unprovedCall)
            return unprovedCall->emitError("A1 Mat zero-tail requires call-free functions; callee UB effects are unproved.");
        return success();
    }

    bool fill(TFillPadOp op) const { return fills.count(op.getOperation()); }
    bool setter(SetValidShapeOp op) const { return setters.count(op.getOperation()); }

    // Validate the complete physical allocation without pretending that its
    // runtime valid rows are full. Only the source's alloc/setter/fill may use
    // this substitution; the actual dynamic TileBufType remains unchanged.
    TileBufType physicalTypeAt(Operation* op, TileBufType type) const
    {
        if (!isa<AllocTileOp, SetValidShapeOp, TFillPadOp>(op) ||
            !isA1MatZeroTailStorage(type) || type.getValidShape().size() != 2 ||
            !ShapedType::isDynamic(type.getValidShape()[0]) ||
            !ShapedType::isDynamic(type.getValidShape()[1])) return type;
        bool found = false;
        const auto check = [&](Value value) {
            if (value.getType() != type) return true;
            found = true;
            auto it = records.find(value);
            if (it == records.end()) return false;
            const auto& record = it->second;
            return op == value.getDefiningOp() || op == record.setter || op == record.fill;
        };
        for (Value value : op->getOperands()) if (!check(value)) return type;
        for (Value value : op->getResults()) if (!check(value)) return type;
        if (!found) return type;
        return TileBufType::get(type.getContext(), type.getShape(), type.getElementType(),
                               type.getMemorySpace(), type.getShape(), type.getConfigAttr());
    }

private:

    // Recheck disjointness at each capability-validation checkpoint, including
    // after buffer-select resolution. No earlier allocator receipt is trusted.
    static llvm::DenseSet<Value> safeScratch(func::FuncOp function) {
        llvm::DenseSet<Value> candidates, safe;
        function.walk([&](TFillPadOp fill) { if (fill.getTmp()) candidates.insert(fill.getTmp()); });
        if (candidates.empty()) return safe;
        struct Span { uint64_t first; uint64_t last; Value value; };
        SmallVector<Span> spans;
        bool unknown = false;
        for (auto argument : function.getArguments()) {
            auto type = dyn_cast<TileBufType>(argument.getType());
            auto space = type ? dyn_cast_or_null<AddressSpaceAttr>(type.getMemorySpace()) : AddressSpaceAttr{};
            if (space && space.getAddressSpace() == AddressSpace::VEC) unknown = true;
        }
        function.walk([&](AllocTileOp alloc) {
            auto type = dyn_cast<TileBufType>(alloc.getResult().getType());
            auto space = type ? dyn_cast_or_null<AddressSpaceAttr>(type.getMemorySpace()) : AddressSpaceAttr{};
            if (!space || space.getAddressSpace() != AddressSpace::VEC) return;
            const int64_t address = constantInt(alloc.getAddr()).value_or(-1);
            uint64_t size = vectorElementBytes(type.getElementType());
            if (address < 0 || type.getShape().empty() || type.getCompactModeI32() != 0) {
                unknown = true; return;
            }
            for (int64_t dimension : type.getShape()) {
                if (dimension <= 0 || size > kA1UBCapacityBytes / static_cast<uint64_t>(dimension)) {
                    unknown = true; return;
                }
                size *= static_cast<uint64_t>(dimension);
            }
            size = ((size + 31) / 32) * 32;
            if (size > kA1UBCapacityBytes || static_cast<uint64_t>(address) > kA1UBCapacityBytes - size) {
                unknown = true; return;
            }
            spans.push_back({static_cast<uint64_t>(address), static_cast<uint64_t>(address) + size, alloc.getResult()});
        });
        // reserve_buffer is not in the A1 allowlist; it cannot silently add an
        // unaccounted region at final validation. The materializer also checks
        // reservations defensively before assigning a new address.
        if (unknown) return safe;
        llvm::sort(spans, [](const Span& a, const Span& b) {
            return a.first < b.first || (a.first == b.first && a.last < b.last);
        });
        DominanceInfo dominance(function.getOperation());
        const auto zeroProducer = [&](Value tmp) {
            TExpandsOp init;
            SmallVector<TFillPadOp> reads;
            // This scan is once per unique candidate allocation, not per fill.
            // No aliases/escapes and no second writer are admitted.
            for (Operation* user : tmp.getUsers()) {
                if (auto expand = dyn_cast<TExpandsOp>(user)) {
                    if (init || expand.getDst() != tmp) return false;
                    init = expand;
                } else if (auto fill = dyn_cast<TFillPadOp>(user)) {
                    if (fill.getTmp() != tmp || fill.getSrc() == tmp || fill.getDst() == tmp) return false;
                    reads.push_back(fill);
                } else {
                    return false;
                }
            }
            if (!init || reads.empty()) return false;
            auto constant = init.getScalar().getDefiningOp<arith::ConstantOp>();
            auto value = constant ? dyn_cast<FloatAttr>(constant.getValue()) : FloatAttr{};
            if (!value || !value.getType().isF16() || !value.getValue().isZero() || value.getValue().isNegative())
                return false;
            for (auto read : reads)
                if (!dominance.dominates(init.getOperation(), read.getOperation())) return false;
            return true;
        };
        uint64_t prefixEnd = 0;
        for (size_t i = 0; i < spans.size(); ++i) {
            const auto& span = spans[i];
            if (candidates.contains(span.value) && prefixEnd <= span.first &&
                (i + 1 == spans.size() || spans[i + 1].first >= span.last) && zeroProducer(span.value)) safe.insert(span.value);
            prefixEnd = std::max(prefixEnd, span.last);
        }
        return safe;
    }

    Operation* unprovedCall = nullptr;
    struct Record { Operation* setter; Operation* fill; };
    llvm::DenseMap<Value, Record> records;
    llvm::DenseMap<Operation*, Value> setters;
    llvm::DenseMap<Operation*, Value> fills;

    void qualify(AllocTileOp alloc, const llvm::DenseMap<Block*, std::map<std::pair<int64_t, int64_t>, Value>>& parents,
                 const llvm::DenseSet<Value>& safeScratchValues)
    {
        const Value source = alloc.getResult();
        const auto type = dyn_cast<TileBufType>(source.getType());
        if (!isA1MatZeroTailStorage(type) || type.getValidShape().size() != 2 ||
            !ShapedType::isDynamic(type.getValidShape()[0]) ||
            !ShapedType::isDynamic(type.getValidShape()[1]) ||
            type.getPadValueI32() != static_cast<int32_t>(PadValue::Null) ||
            constantInt(alloc.getValidRow()).value_or(-1) != type.getShape()[0] ||
            constantInt(alloc.getValidCol()).value_or(-1) != 128) return;
        SetValidShapeOp update;
        TFillPadOp padding;
        for (Operation* user : source.getUsers()) {
            if (auto candidate = dyn_cast<SetValidShapeOp>(user)) {
                if (update || candidate.getSource() != source) return;
                update = candidate;
            } else if (auto candidate = dyn_cast<TFillPadOp>(user)) {
                if (padding || candidate.getSrc() != source || candidate.getDst() == source) return;
                padding = candidate;
            } else {
                return;
            }
        }
        if (!update || !padding || update->getBlock() != padding->getBlock() ||
            !update->isBeforeInBlock(padding.getOperation()) ||
            constantInt(update.getValidCol()).value_or(-1) != 128) return;
        const auto rows = guardedIndexRange(update.getValidRow(), update.getOperation());
        if (!rows || rows->first < 0 || rows->last > type.getShape()[0]) return;
        // Scratch is a dedicated normal allocation; no view/address inference.
        Value tmp = padding.getTmp();
        auto tmpAlloc = tmp ? tmp.getDefiningOp<AllocTileOp>() : AllocTileOp{};
        auto tmpType = tmp ? dyn_cast<TileBufType>(tmp.getType()) : TileBufType{};
        auto tmpSpace = tmpType ? dyn_cast_or_null<AddressSpaceAttr>(tmpType.getMemorySpace()) : AddressSpaceAttr{};
        const int64_t tmpAddress = tmpAlloc ? constantInt(tmpAlloc.getAddr()).value_or(-1) : -1;
        if (tmp && (!safeScratchValues.contains(tmp) || !tmpAlloc || !tmpType || !tmpSpace ||
            tmpSpace.getAddressSpace() != AddressSpace::VEC || !tmpType.getElementType().isF16() ||
            tmpType.getShape().size() != 2 || tmpType.getShape()[0] != 1 || tmpType.getShape()[1] != 2048 ||
            tmpType.getValidShape() != tmpType.getShape() || tmpType.getBLayoutValueI32() != 0 ||
            tmpType.getSLayoutValueI32() != 0 || tmpType.getSFractalSizeI32() != 512 ||
            tmpType.getCompactModeI32() != 0 || tmpType.getPadValueI32() != 0 ||
            tmpAddress < 0 || tmpAddress % 32 || tmpAddress > static_cast<int64_t>(kA1UBCapacityBytes) - 4096))
            return;
        auto destination = padding.getDst().getDefiningOp<AllocTileOp>();
        const auto target = dyn_cast<TileBufType>(padding.getDst().getType());
        if (!destination || !isA1MatZeroTailStorage(target) || target.getShape() != type.getShape() ||
            target.getValidShape() != target.getShape() ||
            target.getPadValueI32() != static_cast<int32_t>(PadValue::Zero) ||
            (padding.getPadValueAttr() && padding.getPadValueAttr().getValue() != PadValue::Zero)) return;
        const int64_t address = constantInt(alloc.getAddr()).value_or(-1);
        const int64_t targetAddress = constantInt(destination.getAddr()).value_or(-1);
        const auto spec = getA1MemorySpec(AddressSpace::MAT);
        if (address < 0 || address != targetAddress || address % spec.alignmentBytes ||
            static_cast<uint64_t>(address) > spec.capacityBytes - type.getShape()[0] * 128 * sizeof(uint16_t)) return;
        auto block = parents.find(alloc->getBlock());
        if (block == parents.end()) return;
        auto parent = block->second.find({address, type.getShape()[0]});
        if (parent == block->second.end()) return;
        Operation* owner = parent->second.getDefiningOp();
        if (owner->getBlock() != alloc->getBlock() || !owner->isBeforeInBlock(alloc.getOperation())) return;
        records.try_emplace(source, Record{update.getOperation(), padding.getOperation()});
        setters.try_emplace(update.getOperation(), source);
        fills.try_emplace(padding.getOperation(), source);
    }
};

LogicalResult validateTile(Operation* op, TileBufType tile, A1IndexStorageCache& indexStorageCache, A1CachedRowProof& rowProof, A1VecRowStoreProof& vecRows, A1FP32RawWritebackProof& fp32Raw, const A1MaskFillProof& maskFill, A1MatZeroTailProof& matTail)
{
    tile = matTail.physicalTypeAt(op, tile);
    auto shape = tile.getShape();
    auto space = dyn_cast_or_null<AddressSpaceAttr>(tile.getMemorySpace());
    if (space && space.getAddressSpace() != AddressSpace::VEC) {
        const auto location = space.getAddressSpace();
        const bool int8 = tile.getElementType().isInteger(8);
        const int64_t k = int8 ? 32 : 16;
        const bool rightMat = location == AddressSpace::MAT &&
                              tile.getSLayoutValueI32() == static_cast<int32_t>(SLayout::ColMajor);
        const bool right = location == AddressSpace::RIGHT || rightMat;
        const bool accumulator = location == AddressSpace::ACC;
        const auto valid = tile.getValidShape();
        if (shape.size() != 2 || valid.size() != 2 || valid[0] <= 0 || valid[0] > shape[0] ||
            valid[1] != shape[1] || (right ? valid[0] != shape[0] : shape[0] - valid[0] >= 16))
            return op->emitError("A1 matrix valid rows must fit their minimal aligned M envelope; K/N stay full.");
        const bool compactRows = !right && location != AddressSpace::MAT && valid[0] < shape[0] &&
                                 tile.getCompactModeI32() == static_cast<int32_t>(CompactMode::Normal);
        if (tile.getCompactModeI32() != 0 && !compactRows)
            return op->emitError("A1 matrix compact storage supports minimal static M tails only.");
        const bool alignedRows = shape[0] >= 16 && shape[0] <= 2048 && shape[0] % 16 == 0;
        const bool wideColumns = shape[1] >= 16 && shape[1] <= 512 && shape[1] % 16 == 0;
        const auto supportedK = [k](int64_t dimension) {
            return dimension >= k && dimension <= 128 && dimension % k == 0;
        };
        const bool int8K256 = int8 && (right ? (shape[0] == 256 && shape[1] == 128)
            : ((location == AddressSpace::MAT && (shape[0] == 16 || shape[0] == 128)) ||
               (location == AddressSpace::LEFT && shape[0] == 16 &&
                tile.getBLayoutValueI32() == static_cast<int32_t>(BLayout::RowMajor) &&
                tile.getSLayoutValueI32() == static_cast<int32_t>(SLayout::RowMajor))) && shape[1] == 256);
        const bool cachedRow = rowProof.rowTypeAt(op, tile);
        if (isA1CachedInt8Mat(tile, 1) && !cachedRow)
            return op->emitError("A1 cached-row alias requires a unique parent, bounded lane and one full-row TLOAD.");
        const bool expertN768 = shape[1] == 768 &&
            ((int8 && right && (shape[0] == 64 || (rightMat && shape[0] == 128))) ||
             (accumulator && tile.getElementType().isInteger(32) && shape[0] == 16));
        if (!(expertN768 || int8K256 || isA1CachedInt8Mat(tile, 16) || cachedRow || isA1LongKInput(tile) || (location == AddressSpace::RIGHT && isA1LongKRight(tile)) ||
              (right ? (supportedK(shape[0]) && wideColumns)
                    : (alignedRows && (accumulator ? wideColumns : supportedK(shape[1]))))))
            return op->emitError(
                "A1 matrix lowering requires full aligned rows, N in [16, 512] and K up to 128 aligned to 16/32.");
        const auto spec = getA1MemorySpec(location);
        if (static_cast<uint64_t>(shape[0] * shape[1] * vectorElementBytes(tile.getElementType())) > spec.capacityBytes)
            return op->emitError("A1 matrix tile exceeds the target memory capacity.");
        const auto row = static_cast<int32_t>(BLayout::RowMajor);
        const auto col = static_cast<int32_t>(BLayout::ColMajor);
        const auto innerRow = static_cast<int32_t>(SLayout::RowMajor);
        const auto innerCol = static_cast<int32_t>(SLayout::ColMajor);
        bool supported = false;
        if (location == AddressSpace::MAT)
            supported = ((tile.getElementType().isF16() || int8) &&
                         (tile.getBLayoutValueI32() == row || tile.getBLayoutValueI32() == col) &&
                         tile.getSLayoutValueI32() == innerRow && tile.getSFractalSizeI32() == 512) ||
                        (rightMat && tile.getBLayoutValueI32() == row && tile.getSFractalSizeI32() == 512);
        if (location == AddressSpace::LEFT)
            supported = (tile.getElementType().isF16() || int8) &&
                        (tile.getBLayoutValueI32() == row ||
                         (tile.getBLayoutValueI32() == col && (shape[0] == 16 || shape[1] == k))) &&
                        tile.getSLayoutValueI32() == innerRow && tile.getSFractalSizeI32() == 512;
        if (location == AddressSpace::RIGHT)
            supported = (int8K256 || supportedK(shape[0]) || isA1LongKRight(tile)) && (tile.getElementType().isF16() || int8) &&
                        tile.getBLayoutValueI32() == row && tile.getSLayoutValueI32() == innerCol &&
                        tile.getSFractalSizeI32() == 512;
        if (location == AddressSpace::ACC)
            supported = (tile.getElementType().isF32() || tile.getElementType().isInteger(32)) &&
                        tile.getBLayoutValueI32() == col && tile.getSLayoutValueI32() == innerRow &&
                        tile.getSFractalSizeI32() == 1024;
        if (!supported)
            return op->emitError("A1 matrix tiles require FP16/INT8 ZZ/NZ Mat, ZZ Left/ZN Right or FP32/INT32 NZ Acc layouts.");
        if (auto alloc = dyn_cast<AllocTileOp>(op)) {
            if (alloc.getAddr()) {
                auto addr = constantInt(alloc.getAddr());
                const auto spec = getA1MemorySpec(location);
                const uint64_t bytes = shape[0] * shape[1] * vectorElementBytes(tile.getElementType());
                if (!cachedRow && (!addr || *addr < 0 || *addr % spec.alignmentBytes || bytes > spec.capacityBytes ||
                    static_cast<uint64_t>(*addr) > spec.capacityBytes - bytes))
                    return op->emitError(
                        "A1 matrix tile address must be static, aligned and within its memory budget.");
            }
        }
        return success();
    }
    if (!space || space.getAddressSpace() != AddressSpace::VEC ||
        (!tile.getElementType().isF16() && !tile.getElementType().isF32() && !tile.getElementType().isBF16() &&
         !tile.getElementType().isInteger(32) && !tile.getElementType().isInteger(8) &&
         !tile.getElementType().isInteger(64)))
        return op->emitError("A1 vector storage requires FP16, FP32, BF16, INT32 or INT8 Vec tiles.");
    if (isA1RawWideNZ(tile, AddressSpace::VEC) || isA1ChannelWideNZ(tile)) {
        const bool channel = isA1ChannelWideNZ(tile);
        if (channel && !isa<AllocTileOp, TDequantChannelOp, TExtractOp>(op))
            return op->emitError("A1 channel NZ Vec storage supports dequantization and row extraction only.");
        if (!channel && !isa<AllocTileOp, TMovOp, TExtractOp>(op))
            return op->emitError("A1 raw NZ Vec storage supports Acc writeback and row extraction only.");
        const uint64_t bytes = static_cast<uint64_t>(16 * tile.getShape()[1] * vectorElementBytes(tile.getElementType()));
        if (auto alloc = dyn_cast<AllocTileOp>(op)) {
            if (tile.getElementType().isF32() && !fp32Raw.writer(alloc.getResult()))
                return op->emitError("A1 vector lowering requires static valid rows and full valid columns.");
            const auto address = constantInt(alloc.getAddr());
            if (!address || *address < 0 || *address % 32 ||
                static_cast<uint64_t>(*address) > kA1UBCapacityBytes - bytes)
                return op->emitError("A1 raw NZ Vec storage requires a static aligned UB allocation.");
        }
        return success();
    }
    if (a1MaskFillPacked(tile)) {
        if (!maskFill.admits(op, tile))
            return op->emitError("A1 packed UINT8 mask requires one dominating cmps producer and sel-only reads.");
        return success();
    }
    const bool indexColumnUse = isA1RowArgMaxIndexUse(op, tile, indexStorageCache);
    const bool integerScalar = tile.getElementType().isInteger(32) && isa<TGetValOp, TSetValOp>(op);
    const bool integerBias = tile.getElementType().isInteger(32) && isa<TAddOp, TColExpandOp>(op);
    const bool vecRowView = isa<SubViewOp>(op) && vecRows.subview(cast<SubViewOp>(op));
    if (isa<IntegerType>(tile.getElementType()) && !isa<AllocTileOp, TLoadOp, TStoreOp, TCvtOp, TMovOp, TExtractOp>(op) &&
        !integerScalar && !integerBias && !indexColumnUse && !vecRowView && !isa<TSelOp>(op) && !isa<TDequantChannelOp>(op) &&
        !(isa<TReshapeOp>(op) && isA1ChannelScaleAlias(cast<TReshapeOp>(op))))
        return op->emitError("A1 integer tiles support storage and quantization conversion only.");
    if (isa<IntegerType>(tile.getElementType()) && tile.getBLayoutValueI32() != 0 && !indexColumnUse)
        return op->emitError("A1 integer storage requires row-major Vec tiles.");
    if (tile.getElementType().isBF16() && !isa<AllocTileOp, TLoadOp, TStoreOp, TCvtOp>(op))
        return op->emitError("A1 BF16 tiles support storage and software conversion, not native arithmetic.");
    if (tile.getElementType().isBF16() && tile.getBLayoutValueI32() != 0)
        return op->emitError("A1 BF16 storage requires row-major Vec tiles.");
    const bool packedColumn = shape.size() == 2 && shape[1] == 1 && tile.getBLayoutValueI32() == 1;
    const auto valid = tile.getValidShape();
    const bool scalarLaneView = shape.size() == 2 && valid.size() == 2 && shape[0] == 1 && valid[0] == 1 &&
                                shape[1] == 32 / vectorElementBytes(tile.getElementType()) && valid[1] > 0 &&
                                valid[1] < shape[1] &&
                                (tile.getElementType().isF16() || tile.getElementType().isF32()) &&
                                !isa<TLoadOp, TStoreOp, TRowSumOp, TRowMaxOp, TColSumOp, TColMaxOp>(op);
    if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0 || valid.size() != 2 || valid[0] <= 0 ||
        valid[0] > shape[0] || (valid[1] != shape[1] && !scalarLaneView) ||
        (!packedColumn && tile.getBLayoutValueI32() != 0) || tile.getSLayoutValueI32() != 0 ||
        tile.getCompactModeI32() != 0)
        return op->emitError("A1 vector lowering requires static valid rows and full valid columns.");
    const unsigned elementBytes = vectorElementBytes(tile.getElementType());
    if ((packedColumn ? shape[0] : shape[1]) % (32 / elementBytes) ||
        shape[0] > static_cast<int64_t>(kA1UBCapacityBytes / elementBytes) / shape[1])
        return op->emitError("A1 vector tile must have 32-byte-aligned rows and fit the 160 KiB UB budget.");
    if (auto alloc = dyn_cast<AllocTileOp>(op)) {
        if (alloc.getAddr()) {
            auto addr = constantInt(alloc.getAddr());
            uint64_t bytes = static_cast<uint64_t>(shape[0] * shape[1]) * elementBytes;
            if ((!addr || *addr < 0 || *addr % 32 ||
                 static_cast<uint64_t>(*addr) > kA1UBCapacityBytes - bytes) && !vecRows.rowAlias(alloc))
                return op->emitError("A1 tile address must be static, aligned, and within the 160 KiB UB budget.");
        }
    }
    return success();
}

bool isNZView(MakeTensorViewOp view)
{
    auto type = cast<TensorViewType>(view.getResult().getType());
    return (view.getLayoutAttr() && view.getLayoutAttr().getLayout() == Layout::NZ) ||
           (type.getLayoutAttr() && type.getLayoutAttr().getLayout() == Layout::NZ);
}

LogicalResult validateNZView(MakeTensorViewOp view)
{
    auto type = cast<TensorViewType>(view.getResult().getType());
    if ((view.getLayoutAttr() && view.getLayoutAttr().getLayout() != Layout::NZ) ||
        (type.getLayoutAttr() && type.getLayoutAttr().getLayout() != Layout::NZ))
        return view.emitError("A1 NZ DMA requires consistent NZ view and type layouts.");
    if ((!type.getElementType().isF16() && !type.getElementType().isInteger(8)) ||
        view.getShape().size() != kPTOLayoutRank || view.getStrides().size() != kPTOLayoutRank)
        return view.emitError("A1 NZ DMA requires a static rank-5 FP16/INT8 blocked tensor view.");
    SmallVector<int64_t, kPTOLayoutRank> shape, strides;
    for (Value value : view.getShape()) {
        auto integer = constantInt(value);
        if (!integer || *integer <= 0)
            return view.emitError("A1 NZ DMA requires positive static shape dimensions.");
        shape.push_back(*integer);
    }
    for (Value value : view.getStrides()) {
        auto integer = constantInt(value);
        if (!integer || *integer <= 0)
            return view.emitError("A1 NZ DMA requires positive static strides.");
        strides.push_back(*integer);
    }
    if (auto error = getNZViewCompatibilityError(shape, strides, vectorElementBytes(type.getElementType())))
        return view.emitError() << "A1 NZ DMA: " << *error;
    return success();
}

LogicalResult validateNZTransfer(Operation* op, Value global, TileBufType tile)
{
    auto partition = global.getDefiningOp<PartitionViewOp>();
    auto view = partition ? partition.getSource().getDefiningOp<MakeTensorViewOp>() : MakeTensorViewOp{};
    if (!partition || !view || !isNZView(view) || failed(validateNZView(view)) ||
        partition.getOffsets().size() != kPTOLayoutRank || partition.getSizes().size() != kPTOLayoutRank)
        return op->emitError("A1 NZ DMA requires a validated rank-5 partition.");
    const auto space = dyn_cast_or_null<AddressSpaceAttr>(tile.getMemorySpace());
    if (!isa<TLoadOp>(op) || !space || space.getAddressSpace() != AddressSpace::MAT ||
        tile.getBLayoutValueI32() != static_cast<int32_t>(BLayout::ColMajor) ||
        tile.getSLayoutValueI32() != static_cast<int32_t>(SLayout::RowMajor) ||
        tile.getValidShape() != tile.getShape())
        return op->emitError("A1 NZ DMA supports read-only full NZ Mat operands.");
    const int64_t c0 = 32 / vectorElementBytes(tile.getElementType());
    const int64_t expected[] = {1, tile.getShape()[1] / c0, tile.getShape()[0] / 16, 16, c0};
    SmallVector<int64_t, kPTOLayoutRank> shape, offsets, sizes;
    for (unsigned axis = 0; axis < kPTOLayoutRank; ++axis) {
        auto extent = constantInt(view.getShape()[axis]);
        auto size = constantInt(partition.getSizes()[axis]);
        auto offset = staticNZIndexRange(partition.getOffsets()[axis]);
        // PA metadata guards must hold where the partition is constructed.
        // Keep static/INT8 behavior and NZ exact-division policy unchanged.
        if (!offset && isa<TLoadOp>(op) && tile.getElementType().isF16() &&
            cast<TensorViewType>(view.getResult().getType()).getElementType().isF16()) {
            const auto conditions = containingThenConditions(partition.getOperation());
            offset = signedIndexRange(partition.getOffsets()[axis], conditions,
                                      true, IndexRangeProfile::NZ, 0);
        }
        if (!extent || !size || *size != expected[axis] || !offset || offset->first < 0 ||
            *size > *extent || offset->last > *extent - *size)
            return op->emitError("A1 NZ partition must match its Mat tile and prove every offset in bounds.");
        shape.push_back(*extent);
        // The shared helper needs exact values only for the two fractal axes.
        offsets.push_back(offset->first == offset->last ? offset->first : ShapedType::kDynamic);
        sizes.push_back(*size);
    }
    if (auto error = getNZSubviewCompatibilityError(shape, offsets, sizes))
        return op->emitError() << "A1 NZ DMA: " << *error;
    return success();
}

// A1 N-D transfers select one row axis plus the contiguous final column axis.
// All remaining partition axes select exactly one logical coordinate.
std::optional<int64_t> exactStaticIndex(Value value)
{
    const auto range = staticNDIndexRange(value);
    return range && range->first == range->last ? std::optional<int64_t>(range->first) : std::nullopt;
}

TileBufType terminalNDTransferTile(PartitionViewOp partition)
{
    // Reusing one immutable descriptor for a load and later store is safe.
    // Do not admit escapes, conditional users, duplicate loads/stores or
    // incompatible geometry merely because each user is a DMA operation.
    TileBufType result;
    Operation* loadUser = nullptr;
    Operation* storeUser = nullptr;
    unsigned count = 0;
    for (Operation* user : partition->getUsers()) {
        if (++count > 2)
            return {};
        Value buffer;
        if (auto load = dyn_cast<TLoadOp>(user)) {
            if (loadUser || load.getSrc() != partition.getResult())
                return {};
            loadUser = user;
            buffer = load.getDst();
        } else if (auto store = dyn_cast<TStoreOp>(user)) {
            if (storeUser || store.getDst() != partition.getResult())
                return {};
            storeUser = user;
            buffer = store.getSrc();
        } else {
            return {};
        }
        auto tile = dyn_cast<TileBufType>(buffer.getType());
        auto space = tile ? dyn_cast_or_null<AddressSpaceAttr>(tile.getMemorySpace()) : AddressSpaceAttr{};
        if (!space || space.getAddressSpace() != AddressSpace::VEC || (result && result != tile))
            return {};
        result = tile;
    }
    if (count == 2 && (!loadUser || !storeUser || loadUser->getBlock() != storeUser->getBlock() ||
                       !loadUser->isBeforeInBlock(storeUser)))
        return {};
    return result;
}

LogicalResult validateNDView(MakeTensorViewOp view)
{
    const auto rank = view.getShape().size();
    const auto type = cast<TensorViewType>(view.getResult().getType());
    if ((rank != 3 && rank != 4) || view.getStrides().size() != rank ||
        (view.getLayoutAttr() && view.getLayoutAttr().getLayout() != Layout::ND) ||
        (type.getLayoutAttr() && type.getLayoutAttr().getLayout() != Layout::ND))
        return view.emitError("A1 strided N-D views require rank 3/4 and ND layout.");
    const auto block = 32 / vectorElementBytes(type.getElementType());
    const auto width = exactStaticIndex(view.getShape().back());
    if (!width || *width <= 0 || *width % block || exactStaticIndex(view.getStrides().back()) != 1)
        return view.emitError("A1 strided N-D views require static aligned contiguous columns.");
    for (unsigned axis = 0; axis < rank; ++axis) {
        const auto extent = exactStaticIndex(view.getShape()[axis]);
        if ((!extent && axis != 0) || (extent && *extent <= 0))
            return view.emitError("A1 strided N-D views permit only a dynamic first extent.");
    }
    for (unsigned axis = 0; axis + 1 < rank; ++axis) {
        const auto stride = exactStaticIndex(view.getStrides()[axis]);
        const auto innerStride = exactStaticIndex(view.getStrides()[axis + 1]);
        const auto innerExtent = exactStaticIndex(view.getShape()[axis + 1]);
        if (!stride || !innerStride || !innerExtent || *stride <= 0 || *innerStride <= 0 ||
            *innerExtent > std::numeric_limits<int64_t>::max() / *innerStride ||
            *stride < *innerExtent * *innerStride || *stride % block)
            return view.emitError("A1 strided N-D views require static non-overlapping aligned strides.");
    }
    return success();
}

LogicalResult validateNDTransfer(Operation* op, PartitionViewOp partition, TileBufType tile)
{
    const auto type = cast<PartitionTensorViewType>(partition.getResult().getType());
    const auto rowAxis = getA1NDTransferRowAxis(type);
    auto view = partition.getSource().getDefiningOp<MakeTensorViewOp>();
    const auto space = dyn_cast_or_null<AddressSpaceAttr>(tile.getMemorySpace());
    if (!rowAxis || !view || terminalNDTransferTile(partition) != tile || !space || space.getAddressSpace() != AddressSpace::VEC ||
        tile.getBLayoutValueI32() != 0 || tile.getSLayoutValueI32() != 0 ||
        tile.getValidShape() != tile.getShape())
        return op->emitError("A1 strided N-D DMA requires a full row-major Vec tile and terminal one-row-axis partition.");
    if (failed(validateNDView(view)))
        return failure();
    const auto rank = partition.getSizes().size();
    if (rank != view.getShape().size() || partition.getOffsets().size() != rank || rank != type.getShape().size())
        return op->emitError("A1 strided N-D DMA requires matching logical ranks.");
    for (unsigned axis = 0; axis < rank; ++axis)
        if (exactStaticIndex(partition.getSizes()[axis]) != type.getShape()[axis])
            return op->emitError("A1 strided N-D DMA requires matching static partition sizes.");
    const auto rows = exactStaticIndex(partition.getSizes()[*rowAxis]);
    const auto cols = exactStaticIndex(partition.getSizes().back());
    if (rows != tile.getShape()[0] || cols != tile.getShape()[1])
        return op->emitError("A1 strided N-D DMA partition must match the selected physical tile axes.");
    const auto block = 32 / vectorElementBytes(tile.getElementType());
    const auto rowStride = *exactStaticIndex(view.getStrides()[*rowAxis]);
    // The native ND burst path uses an int row stride and a 16-bit gap in
    // 32-byte blocks. Keep the new profile within those descriptor fields.
    if (*rows >= 4096 || rowStride > std::numeric_limits<int32_t>::max() ||
        (rowStride - *cols) / block > std::numeric_limits<uint16_t>::max())
        return op->emitError("A1 strided N-D DMA row count or stride exceeds the native burst fields.");
    int64_t remaining = std::numeric_limits<int64_t>::max() / vectorElementBytes(tile.getElementType()) - 1;
    for (unsigned axis = 0; axis < rank; ++axis) {
        const auto size = *exactStaticIndex(partition.getSizes()[axis]);
        const auto extent = exactStaticIndex(view.getShape()[axis]);
        const auto offset = extent
            ? guardedNDIndexRange(partition.getOffsets()[axis], partition.getOperation())
            : (size == 1 ? guardedDynamicRowRange(partition.getOffsets()[axis], view.getShape()[axis],
                                                 partition.getOperation())
                         : std::optional<StaticIndexRange>{});
        if (!offset || offset->first < 0 ||
            (extent && (size > *extent || offset->last > *extent - size)))
            return op->emitError("A1 strided N-D DMA must prove every logical offset in bounds at partition construction.");
        if (axis + 1 == rank && !offset->aligned(block))
            return op->emitError("A1 strided N-D DMA requires an aligned final-column offset.");
        const auto stride = *exactStaticIndex(view.getStrides()[axis]);
        if (size - 1 > remaining || offset->last > remaining - (size - 1))
            return op->emitError("A1 strided N-D DMA address arithmetic must not overflow.");
        const auto last = offset->last + size - 1;
        if (last > remaining / stride)
            return op->emitError("A1 strided N-D DMA address arithmetic must not overflow.");
        remaining -= last * stride;
    }
    return success();
}

LogicalResult validateView(MakeTensorViewOp view)
{
    auto type = cast<TensorViewType>(view.getResult().getType());
    if (isNZView(view))
        return validateNZView(view);
    if (view.getShape().size() == 3 || view.getShape().size() == 4)
        return validateNDView(view);
    if (view.getShape().size() != 2 || view.getStrides().size() != 2)
        return view.emitError("A1 vector lowering requires two-dimensional tensor views.");
    auto rows = constantInt(view.getShape()[0]);
    auto cols = constantInt(view.getShape()[1]);
    auto rowStride = constantInt(view.getStrides()[0]);
    auto colStride = constantInt(view.getStrides()[1]);
    // Compact scalar-output views are unused: scalar stores address the base
    // pointer directly. No DMA instruction consumes these unaligned columns.
    if (view->use_empty() && rows && *rows > 0 && cols == 1 && rowStride == 1 && colStride == 1 &&
        type.getElementType().isF32() &&
        (!view.getLayoutAttr() || view.getLayoutAttr().getLayout() == Layout::ND ||
         view.getLayoutAttr().getLayout() == Layout::DN) &&
        (!type.getLayoutAttr() || type.getLayoutAttr().getLayout() == Layout::ND ||
         type.getLayoutAttr().getLayout() == Layout::DN))
        return success();
    const unsigned block = 32 / vectorElementBytes(type.getElementType());
    const bool packedColumn =
        rows && cols == 1 && rowStride == 1 && colStride && *colStride > 0 && *rows > 0 && *rows % block == 0;
    const bool int8Right = type.getElementType().isInteger(8) && rows && *rows >= 32 && *rows % 32 == 0 && cols &&
                           *cols >= 16 && rowStride == 1 && colStride && *colStride >= *rows && *colStride % 32 == 0;
    auto supportedLayout = [&](Layout layout) {
        return layout == Layout::ND || ((packedColumn || int8Right) && layout == Layout::DN);
    };
    if ((view.getLayoutAttr() && !supportedLayout(view.getLayoutAttr().getLayout())) ||
        (type.getLayoutAttr() && !supportedLayout(type.getLayoutAttr().getLayout())))
        return view.emitError("A1 vector DMA requires ND tensor views or contiguous packed DN columns.");
    if (!packedColumn && !int8Right &&
        (!cols || !rowStride || (rows && *rows <= 0) || *cols <= 0 || *rowStride < *cols || colStride != 1 ||
         *cols % block || *rowStride % block))
        return view.emitError("A1 vector lowering requires static non-overlapping 32-byte-aligned tensor rows.");
    return success();
}

LogicalResult validateTransfer(Operation* op, Value global, Value buffer)
{
    auto tile = dyn_cast<TileBufType>(buffer.getType());
    auto partition = global.getDefiningOp<PartitionViewOp>();
    auto source = partition ? partition.getSource().getDefiningOp<MakeTensorViewOp>() : MakeTensorViewOp{};
    if (tile && source && isNZView(source))
        return validateNZTransfer(op, global, tile);
    if (tile && partition && (partition.getSizes().size() == 3 || partition.getSizes().size() == 4))
        return validateNDTransfer(op, partition, tile);
    if (!tile || !partition || partition.getSizes().size() != 2)
        return op->emitError("A1 DMA requires a two-dimensional partition matching its tile.");
    auto rows = constantInt(partition.getSizes()[0]);
    auto cols = constantInt(partition.getSizes()[1]);
    if (partition.getOffsets().size() != 2)
        return op->emitError("A1 DMA requires two partition offsets.");
    auto view = partition.getSource().getDefiningOp<MakeTensorViewOp>();
    const bool dynamicRows = view && view.getShape().size() == 2 && !constantInt(view.getShape()[0]);
    const auto space = dyn_cast<AddressSpaceAttr>(tile.getMemorySpace());
    const bool fullTile = rows && *rows > 0 && tile.getShape()[0] == *rows &&
                          tile.getValidShape()[0] == *rows && space &&
                          (space.getAddressSpace() == AddressSpace::VEC ||
                           space.getAddressSpace() == AddressSpace::MAT);
    const auto dynamicRow = dynamicRows && fullTile
                                ? guardedDynamicRowRange(partition.getOffsets()[0], view.getShape()[0], op, *rows)
                                : std::optional<StaticIndexRange>{};
    if (dynamicRows && !dynamicRow)
        return op->emitError("A1 dynamic-row DMA requires signed bounds covering the full tile.");
    const auto rowOffset = dynamicRow ? dynamicRow : guardedIndexRange(partition.getOffsets()[0], op);
    const auto colOffset = guardedIndexRange(partition.getOffsets()[1], op);
    const bool int8Right = tile.getElementType().isInteger(8) &&
                           cast<AddressSpaceAttr>(tile.getMemorySpace()).getAddressSpace() == AddressSpace::MAT &&
                           tile.getSLayoutValueI32() == static_cast<int32_t>(SLayout::ColMajor);
    if (!rows || !cols || (*rows != tile.getShape()[0] && *rows != tile.getValidShape()[0]) ||
        *cols != tile.getShape()[1] || !view || !rowOffset || !colOffset || rowOffset->first < 0 ||
        colOffset->first < 0 ||
        !(int8Right ? rowOffset : colOffset)->aligned(32 / vectorElementBytes(tile.getElementType())))
        return op->emitError("A1 DMA requires matching static tile sizes and nonnegative aligned partition offsets.");
    if (failed(validateView(view)))
        return failure();
    const auto viewType = cast<TensorViewType>(view.getResult().getType());
    const bool dn = (view.getLayoutAttr() && view.getLayoutAttr().getLayout() == Layout::DN) ||
                    (viewType.getLayoutAttr() && viewType.getLayoutAttr().getLayout() == Layout::DN);
    if (int8Right != dn && tile.getShape()[1] != 1)
        return op->emitError("A1 matrix DN transfers require INT8 prepacked ZN right operands only.");
    const bool packedTile = tile.getShape()[1] == 1 && tile.getBLayoutValueI32() == 1;
    if (packedTile && (constantInt(view.getShape()[1]) != 1 || constantInt(view.getStrides()[0]) != 1 ||
                       !rowOffset->aligned(32 / vectorElementBytes(tile.getElementType()))))
        return op->emitError("A1 packed column DMA requires a contiguous Mx1 view and aligned row offset.");
    const auto viewRows = constantInt(view.getShape()[0]);
    const int64_t viewCols = *constantInt(view.getShape()[1]);
    const int64_t validRows = tile.getValidShape()[0];
    if (packedTile && validRows != *rows)
        return op->emitError("A1 packed column DMA requires a full valid column.");
    if ((viewRows && (validRows > *viewRows || rowOffset->last > *viewRows - validRows)) ||
        *cols > viewCols || colOffset->last > viewCols - *cols)
        return op->emitError("A1 DMA partition must fit within its source tensor view.");
    // Logical bounds alone do not prevent physical address overflow, even
    // for a static view. Check both stride terms before multiplying or adding.
    const auto maxElements = std::numeric_limits<int64_t>::max() / vectorElementBytes(tile.getElementType());
    const auto rowStride = *constantInt(view.getStrides()[0]);
    const auto colStride = *constantInt(view.getStrides()[1]);
    const auto overflowError = [&]() {
        return op->emitError(viewRows
            ? "A1 DMA requires bounded non-overflowing address arithmetic."
            : "A1 dynamic-row DMA requires bounded non-overflowing address arithmetic.");
    };
    if (validRows - 1 > maxElements - 1 || *cols - 1 > maxElements - 1 ||
        rowOffset->last > maxElements - validRows || colOffset->last > maxElements - *cols)
        return overflowError();
    const auto lastRow = rowOffset->last + validRows - 1;
    const auto lastCol = colOffset->last + *cols - 1;
    if (lastRow > (maxElements - 1) / rowStride ||
        lastCol > (maxElements - 1 - lastRow * rowStride) / colStride)
        return overflowError();
    return success();
}

LogicalResult validateType(Operation* op, Type type, A1IndexStorageCache& indexStorageCache, A1CachedRowProof& rowProof, A1VecRowStoreProof& vecRows, A1FP32RawWritebackProof& fp32Raw, const A1MaskFillProof& maskFill, A1MatZeroTailProof& matTail)
{
    if (auto tile = dyn_cast<TileBufType>(type))
        return validateTile(op, tile, indexStorageCache, rowProof, vecRows, fp32Raw, maskFill, matTail);
    Type element;
    if (auto ptr = dyn_cast<PtrType>(type))
        element = ptr.getElementType();
    if (auto tensor = dyn_cast<TensorViewType>(type))
        element = tensor.getElementType();
    if (auto partition = dyn_cast<PartitionTensorViewType>(type))
        element = partition.getElementType();
    if (element && !element.isF16() && !element.isF32() && !element.isBF16() && !element.isInteger(32) &&
        !element.isInteger(8) && !element.isInteger(64))
        return op->emitError("A1 vector storage requires FP16, FP32, BF16, INT32 or INT8 tensor data.");
    return success();
}
} // namespace

std::optional<unsigned> mlir::pto::getA1NDTransferRowAxis(PartitionTensorViewType partition)
{
    const auto shape = partition.getShape();
    const auto rank = shape.size();
    if ((rank != 3 && rank != 4) ||
        (partition.getLayoutAttr() && partition.getLayoutAttr().getLayout() != Layout::ND))
        return std::nullopt;
    std::optional<unsigned> rowAxis;
    for (unsigned axis = 0; axis < rank; ++axis) {
        if (shape[axis] <= 0)
            return std::nullopt;
        if (axis + 1 != rank && shape[axis] != 1) {
            if (rowAxis)
                return std::nullopt;
            rowAxis = axis;
        }
    }
    return rowAxis.value_or(rank - 2);
}

void mlir::pto::normalizeA1StaticValidShapes(ModuleOp module)
{
    if (!isTargetArchA1(module))
        return;
    module.walk([](AllocTileOp alloc) {
        auto type = dyn_cast<TileBufType>(alloc.getResult().getType());
        if (!type || type.getShape().size() != 2 || type.getValidShape() == type.getShape())
            return;
        // Mutable Mat metadata must retain its runtime fields. Qualify its
        // complete owner/range at validation; do not freeze the initial128.
        if (isA1MatZeroTailStorage(type)) {
            for (Operation* user : alloc.getResult().getUsers())
                if (isa<SetValidShapeOp>(user)) return;
        }
        auto shape = type.getShape();
        auto valid = type.getValidShape();
        if (valid.size() != 2 || shape[0] <= 0 || shape[1] <= 0)
            return;
        auto row =
            ShapedType::isDynamic(valid[0]) ? constantInt(alloc.getValidRow()) : std::optional<int64_t>(valid[0]);
        auto col =
            ShapedType::isDynamic(valid[1]) ? constantInt(alloc.getValidCol()) : std::optional<int64_t>(valid[1]);
        if (!row || !col || *row <= 0 || *row > shape[0] || *col <= 0 || *col > shape[1])
            return;
        // Each SSA use observes the refined allocation type. Explicit valid
        // operands are redundant once the same extents live in the type.
        alloc.getResult().setType(TileBufType::get(
            type.getContext(), shape, type.getElementType(), type.getMemorySpace(), {*row, *col},
            type.getConfigAttr()));
        alloc.getValidRowMutable().clear();
        alloc.getValidColMutable().clear();
    });
}

LogicalResult mlir::pto::validateA1Capabilities(ModuleOp module)
{
    if (!isTargetArchA1(module))
        return success();
    // IR is immutable during validation; never retain this cache across invocations.
    A1IndexStorageCache indexStorageCache;
    A1CachedRowProof rowProof(module);
    A1VecRowStoreProof vecRows(module);
    A1MaskFillProof maskFill(module);
    A1FP32RawWritebackProof fp32Raw(module);
    A1MatZeroTailProof matTail(module);
    if (failed(matTail.validateCallFreedom())) return failure();
    WalkResult result = module.walk([&](Operation* op) -> WalkResult {
        auto reject = [&](StringRef message) {
            op->emitError(message);
            return WalkResult::interrupt();
        };
        if (auto child = dyn_cast<ModuleOp>(op)) {
            if (child != module) {
                if (auto arch = child->getAttrOfType<StringAttr>("pto.target_arch"))
                    if (!arch.getValue().equals_insensitive("a1"))
                        return reject("A1 lowering does not support mixed target architectures.");
            }
        }
        if (op->getName().getDialectNamespace() == "pto" &&
            !isa<
                AddPtrOp, MakeTensorViewOp, PartitionViewOp, AllocTileOp, TLoadOp, TStoreOp, TAddOp, TSubOp, TMulOp, TMaxOp, TMinOp,
                TDivOp, TExpOp, TAddSOp, TMulSOp, TAxpyOp, TMulAccOp, TAbsOp, TSqrtOp, TExpandsOp, TRowExpandOp, TRowExpandMulOp, TRowExpandSubOp, TColExpandOp, TColExpandMulOp, TRowSumOp,
                TRowMaxOp, TRowArgMaxOp, TColSumOp, TColMaxOp, TMovOp, TInsertOp, TMatmulOp, TMatmulAccOp, TCvtOp, SectionCubeOp,
                SectionVectorOp, SetFlagOp, WaitFlagOp, BarrierOp, FenceBarrierAllOp, CmoCacheInvalidOp, TNotifyOp, TWaitOp, GetBlockIdxOp, GetBlockNumOp,
                SubViewOp, TReshapeOp, TGetValOp, TSetValOp, PTOLoadOp, PTOStoreOp, TExtractOp, TDequantChannelOp,
                TCmpSOp, TSelOp, TFillPadOp>(op) &&
            !(isa<SetValidShapeOp>(op) && matTail.setter(cast<SetValidShapeOp>(op))))
            return reject("operation is not yet supported by the A1 EmitC profile.");
        if (isa<TNotifyOp, TWaitOp>(op)) {
            Value signal;
            if (auto notify = dyn_cast<TNotifyOp>(op)) {
                if (notify.getNotifyOp() != NotifyOp::Set)
                    return reject("A1 mailbox notifications require Set.");
                signal = notify.getSignal();
            } else {
                auto wait = cast<TWaitOp>(op);
                if (wait.getCmp() != WaitCmp::EQ)
                    return reject("A1 mailbox waits require EQ.");
                signal = wait.getSignal();
            }
            const auto view = dyn_cast<PartitionTensorViewType>(signal.getType());
            if (!view || !view.getElementType().isInteger(32) || view.getShape() != ArrayRef<int64_t>({1, 1}))
                return reject("A1 mailboxes require a 1x1 INT32 signal partition.");
        }
        if (auto update = dyn_cast<SetValidShapeOp>(op))
            if (!matTail.setter(update))
                return reject("A1 Mat zero-tail metadata requires one bounded dominating setter and exact in-place fill.");
        if (auto fill = dyn_cast<TFillPadOp>(op)) {
            const auto source = dyn_cast<TileBufType>(fill.getSrc().getType());
            const auto space = source ? dyn_cast_or_null<AddressSpaceAttr>(source.getMemorySpace()) : AddressSpaceAttr{};
            if (space && space.getAddressSpace() == AddressSpace::MAT && !matTail.fill(fill))
                return reject("A1 Mat zero-tail fill requires complete NZ64x128 or NZ128x128 storage, a bounded setter and exact alias.");
        }
        if (auto view = dyn_cast<SubViewOp>(op))
            if (!rowProof.subview(view) && !vecRows.subview(view))
                return reject("A1 subview requires a proven M16 INT8 cached-row TLOAD only.");
        if (auto view = dyn_cast<TReshapeOp>(op)) {
            const auto source = dyn_cast<TileBufType>(view.getSrc().getType());
            const auto target = dyn_cast<TileBufType>(view.getResult().getType());
            if (!source || !target)
                return reject("A1 reshape requires explicit tile-buffer operands.");
            if (source.getElementType() != target.getElementType()) {
                if (!isA1ChannelScaleAlias(view))
                    return reject("A1 dtype reinterpret requires a full ND packed INT32-to-INT64 channel scale alias.");
                const auto address = a1ChannelScaleAddress(view.getResult());
                const int64_t bytes = target.getShape()[1] * 8;
                if (!address || *address < 0 || *address % 32 || *address > static_cast<int64_t>(kA1UBCapacityBytes) - bytes)
                    return reject("A1 channel scale alias requires a static aligned equal-byte UB allocation.");
                for (OpOperand& use : view.getResult().getUses()) {
                    auto dequant = dyn_cast<TDequantChannelOp>(use.getOwner());
                    if (!dequant || dequant.getScale() != view.getResult())
                        return reject("A1 packed channel scale alias is read-only and only supports channel dequantization.");
                }
            }
        }
        if (auto dequant = dyn_cast<TDequantChannelOp>(op)) {
            const auto source = cast<TileBufType>(dequant.getSrc().getType());
            const auto sourceSpace = dyn_cast_or_null<AddressSpaceAttr>(source.getMemorySpace());
            if (sourceSpace && sourceSpace.getAddressSpace() == AddressSpace::ACC) {
                const int64_t scale = a1ChannelScaleAddress(dequant.getScale()).value_or(-1);
                auto output = dequant.getDst().getDefiningOp<AllocTileOp>();
                if (!output)
                    return reject("A1 direct channel dequantization requires disjoint bounded scale and FP16 NZ output storage.");
                const int64_t address = constantInt(output.getAddr()).value_or(-1);
                const auto columns = cast<TileBufType>(dequant.getSrc().getType()).getShape()[1];
                if (scale < 0 || address < 0 ||
                    (scale <= address ? address - scale < columns * 8 : scale - address < 16 * columns * 2))
                    return reject("A1 direct channel dequantization requires disjoint bounded scale and FP16 NZ output storage.");
            }
        }

        if (!(isa<TFillPadOp>(op) && matTail.fill(cast<TFillPadOp>(op))) &&
            failed(validateA1MaskFillOperation(op))) return WalkResult::interrupt();

        for (Type type : op->getOperandTypes())
            if (failed(validateType(op, type, indexStorageCache, rowProof, vecRows, fp32Raw, maskFill, matTail)))
                return WalkResult::interrupt();
        for (Type type : op->getResultTypes())
            if (failed(validateType(op, type, indexStorageCache, rowProof, vecRows, fp32Raw, maskFill, matTail)))
                return WalkResult::interrupt();
        for (Region& region : op->getRegions())
            for (Block& block : region)
                for (BlockArgument arg : block.getArguments())
                    if (failed(validateType(op, arg.getType(), indexStorageCache, rowProof, vecRows, fp32Raw, maskFill, matTail)))
                        return WalkResult::interrupt();
        if (auto load = dyn_cast<PTOLoadOp>(op)) {
            Type type = load.getValue().getType();
            // CommContext rank and window pointers are read as aligned 64-bit GM words.
            if (!type.isF16() && !type.isF32() && !type.isInteger(32) && !type.isInteger(64))
                return reject("A1 scalar loads require FP16, FP32, INT32 or INT64.");
        }
        if (auto partition = dyn_cast<PartitionViewOp>(op)) {
            const auto type = cast<PartitionTensorViewType>(partition.getResult().getType());
            if ((type.getRank() == 3 || type.getRank() == 4) &&
                (!getA1NDTransferRowAxis(type) || !terminalNDTransferTile(partition)))
                return reject("A1 strided N-D partitions require exactly one direct Vec DMA consumer or an ordered same-block matching Vec load/store pair.");
        }
        if (auto view = dyn_cast<MakeTensorViewOp>(op))
            if (failed(validateView(view)))
                return WalkResult::interrupt();
        if (auto load = dyn_cast<TLoadOp>(op)) {
            if (load.getPadModeAttr() || load.getPadValue() || load.getLeftPaddingNum() || load.getRightPaddingNum() ||
                load.getInitOutBuffer() || load.getInitCondition() || load.getCachePolicyAttr())
                return reject("A1 load padding, initialization and cache-policy modes are unavailable.");
            const auto tile = dyn_cast<TileBufType>(load.getDst().getType());
            if (!tile)
                return reject("A1 loads require tile-buffer destinations.");
            const auto location = cast<AddressSpaceAttr>(tile.getMemorySpace()).getAddressSpace();
            if (location != AddressSpace::VEC && location != AddressSpace::MAT)
                return reject("A1 loads require a Vec or Mat destination.");
            if (failed(validateTransfer(op, load.getSrc(), load.getDst())))
                return WalkResult::interrupt();
        }
        if (auto store = dyn_cast<TStoreOp>(op)) {
            if (store.getFp() || store.getPreQuantScalar() || store.getAtomicType() != AtomicType::AtomicNone ||
                store.getStPhase() != STPhase::Unspecified || store.getReluPreMode() != ReluPreMode::NoRelu)
                return reject("A1 store quantization, atomics, unit flags and relu modes are unavailable.");
            const auto tile = dyn_cast<TileBufType>(store.getSrc().getType());
            if (!tile)
                return reject("A1 stores require tile-buffer sources.");
            if (cast<AddressSpaceAttr>(tile.getMemorySpace()).getAddressSpace() != AddressSpace::VEC)
                return reject("A1 stores require explicit accumulator-to-vector writeback.");
            if (failed(validateTransfer(op, store.getDst(), store.getSrc())))
                return WalkResult::interrupt();
        }
        auto locationOf = [](Value value) -> std::optional<AddressSpace> {
            auto tile = dyn_cast<TileBufType>(value.getType());
            auto space = tile ? dyn_cast_or_null<AddressSpaceAttr>(tile.getMemorySpace()) : AddressSpaceAttr{};
            return space ? std::optional<AddressSpace>(space.getAddressSpace()) : std::nullopt;
        };
        if (isa<TAddOp, TSubOp, TMulOp, TDivOp, TExpOp, TAddSOp, TMulSOp, TAbsOp, TSqrtOp,
                TMaxOp, TMinOp>(op))
            for (Value operand : op->getOperands())
                if (auto tile = dyn_cast<TileBufType>(operand.getType())) {
                    const bool packed = tile.getShape()[1] == 1 && tile.getBLayoutValueI32() == 1;
                    if (locationOf(operand) != AddressSpace::VEC || (tile.getBLayoutValueI32() != 0 && !packed))
                        return reject("A1 vector arithmetic requires row-major Vec or packed-column operands.");
                }
        if (auto axpy = dyn_cast<TAxpyOp>(op)) {
            auto src = dyn_cast<TileBufType>(axpy.getSrc().getType());
            auto dst = dyn_cast<TileBufType>(axpy.getDst().getType());
            if (!src || !dst || src != dst || !src.getElementType().isF32() ||
                locationOf(axpy.getSrc()) != AddressSpace::VEC || src.getBLayoutValueI32() != 0 ||
                src.getValidShape() != src.getShape())
                return reject("A1 TAXPY requires matching full row-major FP32 Vec tiles.");
        }
        if (isa<TRowArgMaxOp>(op)) {
            if (op->getNumOperands() != 3)
                return reject("A1 row argmax requires source, full-size scratch and index destination.");
            Value source = op->getOperand(0), scratch = op->getOperand(1), destination = op->getOperand(2);
            auto src = dyn_cast<TileBufType>(source.getType());
            auto tmp = dyn_cast<TileBufType>(scratch.getType());
            auto dst = dyn_cast<TileBufType>(destination.getType());
            const auto fullRow = [](TileBufType tile) {
                if (!tile)
                    return false;
                const auto shape = tile.getShape();
                const auto valid = tile.getValidShape();
                const auto space = dyn_cast_or_null<AddressSpaceAttr>(tile.getMemorySpace());
                return space && space.getAddressSpace() == AddressSpace::VEC && tile.getElementType().isF32() &&
                       shape.size() == 2 && shape[0] == 1 && shape[1] == 128 && valid == shape &&
                       tile.getBLayoutValueI32() == 0 && tile.getSLayoutValueI32() == 0 &&
                       tile.getCompactModeI32() == 0;
            };
            if (!fullRow(src) || !fullRow(tmp) || !dst || !isA1RowArgMaxIndexType(dst))
                return reject("A1 row argmax requires full FP32 1x128 source/scratch and a packed INT32 8x1 index carrier with one valid row.");
            // Profile sizes are fixed before computing byte spans: no dynamic
            // shape products or unchecked interval endpoint additions.
            const auto spanBegin = [](Value value, int64_t bytes) -> std::optional<int64_t> {
                auto alloc = value.getDefiningOp<AllocTileOp>();
                const auto address = alloc ? constantInt(alloc.getAddr()) : std::optional<int64_t>{};
                if (!address || *address < 0 || *address % 32 ||
                    *address > static_cast<int64_t>(kA1UBCapacityBytes) - bytes)
                    return std::nullopt;
                return address;
            };
            const auto sb = spanBegin(source, 512), tb = spanBegin(scratch, 512), db = spanBegin(destination, 32);
            if (!sb || !tb || !db)
                return reject("A1 row argmax requires resolved bounded static Vec allocations.");
            const auto overlap = [](int64_t a, int64_t bytesA, int64_t b, int64_t bytesB) {
                return a < b + bytesB && b < a + bytesA;
            };
            if (overlap(*sb, 512, *tb, 512) || overlap(*sb, 512, *db, 32) || overlap(*tb, 512, *db, 32))
                return reject("A1 row argmax requires disjoint source, scratch and index storage.");
        }

        if (isa<TRowExpandMulOp, TRowExpandSubOp, TColExpandMulOp>(op)) {
            // A1 implements the no-tmp public forms only. General tile checks
            // have already established alignment, static validity and UB bounds.
            if (op->getNumOperands() != 3)
                return reject("A1 broadcast binary supports the no-tmp form only.");
            Value values = op->getOperand(0), factor = op->getOperand(1), destination = op->getOperand(2);
            auto src = cast<TileBufType>(values.getType());
            auto factorType = cast<TileBufType>(factor.getType());
            auto dst = cast<TileBufType>(destination.getType());
            const auto shape = dst.getShape();
            const auto factorShape = factorType.getShape();
            const auto factorValid = factorType.getValidShape();
            const int64_t elementBytes = vectorElementBytes(dst.getElementType());
            const bool packed = factorShape.size() == 2 && factorShape == factorValid &&
                                factorShape[0] == shape[0] && factorShape[1] * elementBytes == 32 &&
                                factorType.getBLayoutValueI32() == 0 && (shape[1] * elementBytes) % 256 == 0 &&
                                shape[1] * elementBytes / 256 <= 255;
            const bool scalarMul = isa<TRowExpandMulOp>(op) && factorShape.size() == 2 &&
                                   factorValid.size() == 2 && factorShape[1] == 1 &&
                                   factorShape[0] >= shape[0] && factorValid[0] == shape[0] &&
                                   factorValid[1] == 1 && factorType.getBLayoutValueI32() == 1;
            const bool colMultiply = isa<TColExpandMulOp>(op);
            const bool queryRow = dst.getElementType().isF32() && shape.size() == 2 &&
                                  shape[0] > 0 && shape[1] >= 64 && shape[1] % 64 == 0 && shape[1] / 8 <= 255 &&
                                  factorShape.size() == 2 && factorShape == factorValid &&
                                  factorShape[0] == 1 && factorShape[1] == shape[1] &&
                                  factorType.getBLayoutValueI32() == 0;
            if (locationOf(values) != AddressSpace::VEC || locationOf(factor) != AddressSpace::VEC ||
                locationOf(destination) != AddressSpace::VEC ||
                (!dst.getElementType().isF16() && !dst.getElementType().isF32()) ||
                src.getElementType() != dst.getElementType() || factorType.getElementType() != dst.getElementType() ||
                src.getShape() != shape || src.getValidShape() != shape || dst.getValidShape() != shape ||
                src.getBLayoutValueI32() != 0 || dst.getBLayoutValueI32() != 0 ||
                src.getSLayoutValueI32() != 0 || dst.getSLayoutValueI32() != 0 ||
                src.getCompactModeI32() != 0 || dst.getCompactModeI32() != 0 ||
                !(colMultiply ? queryRow : (packed || scalarMul)) || factorType.getSLayoutValueI32() != 0 ||
                factorType.getCompactModeI32() != 0)
                return reject("A1 broadcast binary requires matching full Vec values and a supported factor layout.");
            // Bounds are physical allocation spans, including factor padding.
            // Require resolved static allocations so unknown aliases fail closed.
            auto allocationSpan = [](Value value, int64_t& begin, int64_t& end) {
                auto alloc = value.getDefiningOp<AllocTileOp>();
                auto address = alloc ? constantInt(alloc.getAddr()) : std::optional<int64_t>{};
                const auto type = cast<TileBufType>(value.getType());
                const int64_t bytes = type.getShape()[0] * type.getShape()[1] *
                                      vectorElementBytes(type.getElementType());
                if (!address || *address < 0 || bytes <= 0 || bytes > static_cast<int64_t>(kA1UBCapacityBytes) ||
                    *address > static_cast<int64_t>(kA1UBCapacityBytes) - bytes)
                    return false;
                begin = *address;
                end = begin + bytes;
                return true;
            };
            int64_t vb, ve, fb, fe, db, de;
            if (!allocationSpan(values, vb, ve) || !allocationSpan(factor, fb, fe) ||
                !allocationSpan(destination, db, de))
                return reject("A1 broadcast binary requires resolved bounded static Vec allocations.");
            const auto overlaps = [](int64_t a, int64_t endA, int64_t b, int64_t endB) {
                return a < endB && b < endA;
            };
            if (overlaps(fb, fe, vb, ve) || overlaps(fb, fe, db, de) ||
                (overlaps(vb, ve, db, de) && (vb != db || ve != de)))
                return reject(colMultiply ? "A1 column multiply requires disjoint factor storage and exact-or-disjoint value storage."
                                          : "A1 row-expand multiply requires disjoint factor storage and exact-or-disjoint value storage.");
        }
        if (isa<TRowExpandOp, TColExpandOp>(op)) {
            Value source = op->getOperand(0), destination = op->getOperand(1);
            auto src = cast<TileBufType>(source.getType());
            auto dst = cast<TileBufType>(destination.getType());
            const bool row = isa<TRowExpandOp>(op);
            if (locationOf(source) != AddressSpace::VEC || locationOf(destination) != AddressSpace::VEC ||
                dst.getBLayoutValueI32() != 0 || src.getBLayoutValueI32() != (row ? 1 : 0))
                return reject(
                    "A1 expansion requires a row-major Vec destination and packed Mx1 or row-major 1xN source.");
            auto sa = source.getDefiningOp<AllocTileOp>(), da = destination.getDefiningOp<AllocTileOp>();
            const int64_t sp = sa ? constantInt(sa.getAddr()).value_or(-1) : -1;
            const int64_t dp = da ? constantInt(da.getAddr()).value_or(-1) : -1;
            const int64_t sb = src.getShape()[0] * src.getShape()[1] * vectorElementBytes(src.getElementType());
            const int64_t db = dst.getShape()[0] * dst.getShape()[1] * vectorElementBytes(dst.getElementType());
            const bool alias = !row && (source == destination || (sp >= 0 && dp == sp));
            if (!alias && (source == destination || (sp >= 0 && dp >= 0 && sp < dp + db && dp < sp + sb)))
                return reject("A1 expansion requires disjoint storage except exact first-row column sources.");
        }
        if (isa<TRowSumOp, TRowMaxOp, TColSumOp, TColMaxOp>(op)) {
            for (Value operand : op->getOperands())
                if (locationOf(operand) != AddressSpace::VEC)
                    return reject("A1 reductions require Vec operands.");
            for (unsigned i = 0; i < op->getNumOperands(); ++i) {
                for (unsigned j = i + 1; j < op->getNumOperands(); ++j) {
                    Value a = op->getOperand(i), b = op->getOperand(j);
                    auto aa = a.getDefiningOp<AllocTileOp>(), ba = b.getDefiningOp<AllocTileOp>();
                    const int64_t ap = aa ? constantInt(aa.getAddr()).value_or(-1) : -1;
                    const int64_t bp = ba ? constantInt(ba.getAddr()).value_or(-1) : -1;
                    auto at = cast<TileBufType>(a.getType()), bt = cast<TileBufType>(b.getType());
                    const int64_t ab = at.getShape()[0] * at.getShape()[1] * vectorElementBytes(at.getElementType());
                    const int64_t bb = bt.getShape()[0] * bt.getShape()[1] * vectorElementBytes(bt.getElementType());
                    const bool firstRowAlias = isa<TColSumOp, TColMaxOp>(op) && op->getNumOperands() == 2 &&
                                               bt.getShape()[0] == 1 && at.getShape()[1] == bt.getShape()[1] &&
                                               (a == b || (ap >= 0 && bp == ap));
                    if (!firstRowAlias && (a == b || (ap >= 0 && bp >= 0 && ap < bp + bb && bp < ap + ab)))
                        return reject("A1 reductions require disjoint storage except exact first-row column results.");
                }
            }
            if (isa<TRowSumOp, TRowMaxOp>(op)) {
                if (op->getNumOperands() != 3)
                    return reject("A1 row reductions require explicit full-size scratch.");
                auto source = cast<TileBufType>(op->getOperand(0).getType());
                auto scratch = cast<TileBufType>(op->getOperand(1).getType());
                if (source.getBLayoutValueI32() != 0 || scratch.getBLayoutValueI32() != 0 ||
                    scratch.getShape()[0] < source.getShape()[0] || scratch.getShape()[1] < source.getShape()[1])
                    return reject("A1 row reductions require row-major source and full-size row-major scratch.");
            }
        }
        if (auto sum = dyn_cast<TColSumOp>(op))
            if (sum.getTmp() || sum.getIsBinary())
                return reject("A1 column sum supports the sequential form without scratch only.");
        if (auto fill = dyn_cast<TExpandsOp>(op))
            if (locationOf(fill.getDst()) != AddressSpace::VEC ||
                cast<TileBufType>(fill.getDst().getType()).getBLayoutValueI32() != 0)
                return reject("A1 scalar broadcast requires a Vec destination.");
        if (auto divide = dyn_cast<TDivOp>(op))
            if (divide.getPrecisionType() != DivPrecision::Default)
                return reject("A1 division supports default precision only.");
        if (auto squareRoot = dyn_cast<TSqrtOp>(op))
            if (squareRoot.getPrecisionType() != SqrtPrecision::Default)
                return reject("A1 square root supports default precision only.");
        if (auto exponential = dyn_cast<TExpOp>(op))
            if (exponential.getPrecisionType() != ExpPrecision::Default)
                return reject("A1 exponential supports default precision only.");
        if (auto insert = dyn_cast<TInsertOp>(op)) {
            auto from = dyn_cast<TileBufType>(insert.getSrc().getType());
            auto to = dyn_cast<TileBufType>(insert.getDst().getType());
            auto full = [](TileBufType tile) {
                const auto space = tile ? dyn_cast_or_null<AddressSpaceAttr>(tile.getMemorySpace()) : AddressSpaceAttr{};
                return space && space.getAddressSpace() == AddressSpace::VEC && tile.getElementType().isF16() &&
                    tile.getShape().size() == 2 && tile.getShape()[0] >= 1 && tile.getShape()[0] <= 16 &&
                    tile.getShape()[1] >= 16 && tile.getShape()[1] <= 768 && tile.getShape()[1] % 16 == 0 &&
                    tile.getValidShape() == tile.getShape() &&
                    tile.getBLayoutValueI32() == static_cast<int32_t>(BLayout::RowMajor) &&
                    tile.getSLayoutValueI32() == static_cast<int32_t>(SLayout::NoneBox) && tile.getSFractalSizeI32() == 512;
            };
            const auto row = staticIndexRange(insert.getIndexRow());
            const auto col = staticIndexRange(insert.getIndexCol());
            if (!full(from) || !full(to) || !a1FP16TransferAllocation(insert.getSrc()) ||
                !a1FP16TransferAllocation(insert.getDst()) || !row || !col ||
                row->first < 0 || row->last > to.getShape()[0] - from.getShape()[0] ||
                col->first < 0 || col->last > to.getShape()[1] - from.getShape()[1] || !col->aligned(16) ||
                insert.getFp() || insert.getPreQuantScalar() || insert.getAccToVecModeAttr() ||
                insert.getTinsertModeAttr() || insert.getReluPreMode() != ReluPreMode::NoRelu)
                return reject("A1 Vec insert requires bounded aligned full FP16 ND windows within16x768 without epilogues.");
        }
        if (auto move = dyn_cast<TMovOp>(op)) {
            const auto src = locationOf(move.getSrc());
            const auto dst = locationOf(move.getDst());
            if (move.getFp() || move.getPreQuantScalar() || move.getGrpAxisAttr() || move.getNumResults() ||
                move.getReluPreMode() != ReluPreMode::NoRelu)
                return reject("A1 matrix moves do not support auxiliary operands, results or fused modes.");
            if (src == AddressSpace::VEC && dst == AddressSpace::MAT) {
                const auto from = cast<TileBufType>(move.getSrc().getType());
                const auto to = cast<TileBufType>(move.getDst().getType());
                if (move.getAccToVecModeAttr() ||
                    !((isA1FP16VecMatMove(from, to) && a1FP16TransferAllocation(move.getSrc()) && a1FP16TransferAllocation(move.getDst())) ||
                      (isA1Int8VecMatMove(from, to) && a1Int8TransferAllocation(move.getSrc()) && a1Int8TransferAllocation(move.getDst()))))
                    return reject("A1 Vec-to-Mat packing requires resolved full aligned FP16 ND16xK and ZZ16xK allocations, K16..128.");
            } else if (src == AddressSpace::MAT && (dst == AddressSpace::LEFT || dst == AddressSpace::RIGHT)) {
                if (cast<TileBufType>(move.getSrc().getType()).getShape() !=
                    cast<TileBufType>(move.getDst().getType()).getShape() ||
                    cast<TileBufType>(move.getSrc().getType()).getValidShape() !=
                    cast<TileBufType>(move.getDst().getType()).getValidShape())
                    return reject("A1 matrix operand moves require matching shapes and valid regions.");
                const auto from = cast<TileBufType>(move.getSrc().getType());
                const auto to = cast<TileBufType>(move.getDst().getType());
                if (dst == AddressSpace::RIGHT && to.getShape()[0] == 1024 &&
                    !isA1LongKRightMove(from, to))
                    return reject("A1 long-K Right move requires full FP16 RM Mat1024x16 to ZN Right.");
                if (dst == AddressSpace::RIGHT && from.getElementType().isF16() &&
                    from.getBLayoutValueI32() == static_cast<int32_t>(BLayout::ColMajor) &&
                    from.getSLayoutValueI32() == static_cast<int32_t>(SLayout::RowMajor) &&
                    from.getShape()[0] <= 128 && from.getShape()[1] <= 128 &&
                    (from.getShape()[0] > 16 || from.getShape()[1] > 16) &&
                    (!isA1FP16NZRightMove(from, to) || !a1FP16TransferAllocation(move.getSrc()) ||
                     !a1FP16TransferAllocation(move.getDst())))
                    return reject("A1 FP16 NZ-to-Right packing requires full resolved aligned K16..128 by N16..128 allocations.");
                if (move.getAccToVecModeAttr())
                    return reject("A1 operand moves do not accept accumulator modes.");
            } else if (src == AddressSpace::ACC && dst == AddressSpace::VEC) {
                auto tile = cast<TileBufType>(move.getDst().getType());
                const auto source = cast<TileBufType>(move.getSrc().getType());
                if (isA1RawWideNZ(tile, AddressSpace::VEC)) {
                    if (!isA1RawWideNZ(source, AddressSpace::ACC) || source.getShape() != tile.getShape() ||
                        source.getElementType() != tile.getElementType() ||
                        (tile.getElementType().isF32() && fp32Raw.writer(move.getDst()) != move.getOperation()) ||
                        source.getConfigAttr() != tile.getConfigAttr() || !move.getAccToVecModeAttr() ||
                        move.getAccToVecModeAttr().getValue() != AccToVecMode::SingleModeVec0)
                        return reject("A1 raw writeback requires full matching INT32 NZ16xN and single_mode_vec0.");
                    return WalkResult::advance();
                }
                if (tile.getShape()[0] != cast<TileBufType>(move.getSrc().getType()).getShape()[0] ||
                    tile.getShape()[1] != 16 ||
                    cast<TileBufType>(move.getSrc().getType()).getShape()[1] != 16 ||
                    tile.getElementType() != cast<TileBufType>(move.getSrc().getType()).getElementType() ||
                    (!tile.getElementType().isF32() && !tile.getElementType().isInteger(32)) ||
                    !move.getAccToVecModeAttr() ||
                    move.getAccToVecModeAttr().getValue() != AccToVecMode::SingleModeVec0)
                    return reject("A1 writeback requires matching FP32 ND Nx16 Vec and explicit single_mode_vec0.");
            } else if (src == AddressSpace::VEC && dst == AddressSpace::VEC) {
                auto from = cast<TileBufType>(move.getSrc().getType());
                auto to = cast<TileBufType>(move.getDst().getType());
                if (!from.getElementType().isF32() || !to.getElementType().isF32() ||
                    from.getShape() != to.getShape() || from.getValidShape() != from.getShape() ||
                    to.getValidShape() != to.getShape() || from.getBLayoutValueI32() != to.getBLayoutValueI32() ||
                    move.getAccToVecModeAttr())
                    return reject("A1 Vec moves require identical full FP32 contiguous layouts without fused modes.");
            } else {
                return reject("A1 matrix moves require Mat-to-Left/Right or Acc-to-Vec.");
            }
        }
        if (auto extract = dyn_cast<TExtractOp>(op)) {
            const auto source = cast<TileBufType>(extract.getSrc().getType());
            const auto target = cast<TileBufType>(extract.getDst().getType());
            const auto row = staticIndexRange(extract.getIndexRow());
            const auto col = staticIndexRange(extract.getIndexCol());
            if (locationOf(extract.getSrc()) == AddressSpace::VEC &&
                locationOf(extract.getDst()) == AddressSpace::VEC) {
                if (isA1RawWideNZ(source, AddressSpace::VEC) || isA1ChannelWideNZ(source)) {
                    const bool rowMatches = isA1ChannelWideNZ(source)
                        ? isA1ChannelWideRow(target, source.getShape()[1])
                        : isA1RawWideRow(target, source.getShape()[1], source.getElementType());
                    if (!rowMatches ||
                        !row || row->first < 0 || row->last > 16 - target.getShape()[0] ||
                        (source.getElementType().isF32() && !fp32Raw.writtenBefore(extract.getSrc(), op)) ||
                        !col || col->first != 0 || col->last != 0 ||
                        extract.getFp() || extract.getPreQuantScalar() || extract.getAccToVecModeAttr() ||
                        extract.getReluPreMode() != ReluPreMode::NoRelu ||
                        !a1RawWideRowBuffersDisjoint(extract.getSrc(), extract.getDst()))
                        return reject(source.getElementType().isF32()
                            ? "A1 FP32 raw NZ extract requires a bounded full-width R-row window, dominating writeback and disjoint storage."
                            : "A1 raw NZ row extraction requires lane0..15, column0 and disjoint full ND1xN.");
                    return WalkResult::advance();
                }
                const int64_t block = source.getElementType().isF16() ? 16 : 8;
                if ((!source.getElementType().isF16() && !source.getElementType().isF32()) ||
                    source.getElementType() != target.getElementType() ||
                    source.getValidShape() != source.getShape() || target.getValidShape() != target.getShape() ||
                    source.getBLayoutValueI32() != 0 || target.getBLayoutValueI32() != 0 ||
                    source.getSLayoutValueI32() != static_cast<int32_t>(SLayout::NoneBox) ||
                    target.getSLayoutValueI32() != static_cast<int32_t>(SLayout::NoneBox) ||
                    source.getShape()[1] % block || target.getShape()[1] % block ||
                    !row || !col || row->first < 0 || col->first < 0 || row->last > 65535 || col->last > 65535 ||
                    row->last > source.getShape()[0] - target.getShape()[0] ||
                    col->last > source.getShape()[1] - target.getShape()[1] || !col->aligned(block) ||
                    extract.getFp() || extract.getPreQuantScalar() || extract.getAccToVecModeAttr() ||
                    extract.getReluPreMode() != ReluPreMode::NoRelu)
                    return reject("A1 Vec extract requires bounded aligned uint16 windows in full FP16/FP32 ND tiles.");
                return WalkResult::advance();
            }
            if (locationOf(extract.getSrc()) == AddressSpace::MAT) {
                const auto destination = locationOf(extract.getDst());
                const bool left = destination == AddressSpace::LEFT;
                const int64_t block = source.getElementType().isInteger(8) ? 32 : 16;
                const bool preserved = left ? (source.getShape()[0] == target.getShape()[0] &&
                                               source.getValidShape()[0] == target.getValidShape()[0])
                                            : source.getShape()[1] == target.getShape()[1];
                const bool bounded = row && col && row->first >= 0 && col->first >= 0 &&
                    (left ? (row->first == 0 && row->last == 0 &&
                             target.getShape()[1] <= source.getShape()[1] && col->aligned(block) &&
                             col->last <= source.getShape()[1] - target.getShape()[1])
                          : (col->first == 0 && col->last == 0 &&
                             target.getShape()[0] <= source.getShape()[0] && row->aligned(block) &&
                             row->last <= source.getShape()[0] - target.getShape()[0]));
                if ((!left && destination != AddressSpace::RIGHT) || !preserved || !bounded ||
                    source.getElementType() != target.getElementType() ||
                    target.getBLayoutValueI32() != 0 ||
                    target.getSLayoutValueI32() != static_cast<int32_t>(
                        left ? SLayout::RowMajor : SLayout::ColMajor) ||
                    (source.getSLayoutValueI32() != target.getSLayoutValueI32() &&
                     !(isA1LongKRightMove(source, target) && row && col &&
                       row->first == 0 && row->last == 0 && col->first == 0 && col->last == 0)) ||
                    extract.getFp() || extract.getPreQuantScalar() || extract.getAccToVecModeAttr() ||
                    extract.getReluPreMode() != ReluPreMode::NoRelu)
                    return reject("A1 Mat extract requires bounded aligned K slices into ZZ Left or ZN Right.");
                return WalkResult::advance();
            }
            if (locationOf(extract.getSrc()) != AddressSpace::ACC ||
                locationOf(extract.getDst()) != AddressSpace::VEC ||
                target.getShape()[0] != source.getShape()[0] || target.getShape()[1] != 16 ||
                target.getValidShape()[0] != source.getValidShape()[0] ||
                source.getElementType() != target.getElementType() || target.getBLayoutValueI32() != 0 ||
                !row || row->first != 0 || row->last != 0 || !col || col->first < 0 ||
                col->last > source.getShape()[1] - 16 || !col->aligned(16) ||
                extract.getFp() || extract.getPreQuantScalar() || extract.getAccToVecModeAttr() ||
                extract.getReluPreMode() != ReluPreMode::NoRelu)
                return reject("A1 extract requires a bounded aligned full-height Acc column into matching ND Mx16 Vec.");
        }
        if (auto matmul = dyn_cast<TMatmulOp>(op)) {
            if (failed(validateA1LongKMatmul(op, matmul.getLhs(), matmul.getRhs(), matmul.getDst())))
                return WalkResult::interrupt();
            if (locationOf(matmul.getLhs()) != AddressSpace::LEFT ||
                locationOf(matmul.getRhs()) != AddressSpace::RIGHT ||
                locationOf(matmul.getDst()) != AddressSpace::ACC || matmul.getNumResults() ||
                matmul.getAccPhase() != AccPhase::Unspecified)
                return reject("A1 matrix multiplication requires Left/Right-to-Acc without unit flags or results.");
        }
        if (auto matmul = dyn_cast<TMatmulAccOp>(op)) {
            if (failed(validateA1LongKMatmul(op, matmul.getLhs(), matmul.getRhs(), matmul.getDst())))
                return WalkResult::interrupt();
            if (locationOf(matmul.getAccIn()) != AddressSpace::ACC ||
                locationOf(matmul.getLhs()) != AddressSpace::LEFT ||
                locationOf(matmul.getRhs()) != AddressSpace::RIGHT ||
                locationOf(matmul.getDst()) != AddressSpace::ACC || matmul.getNumResults() ||
                matmul.getAccPhase() != AccPhase::Unspecified)
                return reject("A1 matrix accumulation requires Acc/Left/Right without unit flags or results.");
            if (matmul.getAccIn() != matmul.getDst())
                return reject("A1 matrix accumulation requires the same input/output accumulator SSA buffer.");
        }
        if (auto convert = dyn_cast<TCvtOp>(op)) {
            auto source = dyn_cast<TileBufType>(convert.getSrc().getType());
            auto destination = dyn_cast<TileBufType>(convert.getDst().getType());
            if (!source || !destination)
                return reject("A1 conversion requires tile-buffer operands.");
            const auto srcType = source.getElementType();
            const auto dstType = destination.getElementType();
            const bool fromBf16 = srcType.isBF16();
            const bool toBf16 = dstType.isBF16();
            const bool bf16Conversion = fromBf16 || toBf16;
            const bool toInt32 = srcType.isF32() && dstType.isInteger(32);
            const bool toFloat = srcType.isInteger(32) && dstType.isF32();
            const bool toInt8 = srcType.isF16() && dstType.isInteger(8);
            const bool quantizedConversion = toInt32 || toFloat || toInt8;
            const bool supportedPair =
                quantizedConversion ||
                (bf16Conversion ? ((fromBf16 && dstType.isF32()) || (srcType.isF32() && toBf16)) :
                                  ((srcType.isF16() && dstType.isF32()) || (srcType.isF32() && dstType.isF16())));
            const bool supportedRounding = quantizedConversion ? ((toInt32 && convert.getRmode() == RoundMode::RINT) ||
                                                                  (toFloat && convert.getRmode() == RoundMode::NONE) ||
                                                                  (toInt8 && convert.getRmode() == RoundMode::TRUNC)) :
                                                                 (convert.getRmode() == RoundMode::NONE ||
                                                                  (toBf16 && convert.getRmode() == RoundMode::RINT));
            if (locationOf(convert.getSrc()) != AddressSpace::VEC ||
                locationOf(convert.getDst()) != AddressSpace::VEC || !supportedPair ||
                source.getBLayoutValueI32() != 0 || destination.getBLayoutValueI32() != 0 || convert.getTmp() ||
                !supportedRounding || (convert.getSatMode() != SaturationMode::OFF && !toInt32 && !toInt8))
                return reject("A1 conversion requires qualified floating or quantization Vec pairs and rounding, "
                              "saturation ON only for integer destinations and no scratch.");
            auto sourceAlloc = convert.getSrc().getDefiningOp<AllocTileOp>();
            auto destinationAlloc = convert.getDst().getDefiningOp<AllocTileOp>();
            auto sourceAddress = sourceAlloc ? constantInt(sourceAlloc.getAddr()) : std::nullopt;
            auto destinationAddress = destinationAlloc ? constantInt(destinationAlloc.getAddr()) : std::nullopt;
            if (sourceAddress && destinationAddress) {
                const auto sourceBytes =
                    source.getShape()[0] * source.getShape()[1] * vectorElementBytes(source.getElementType());
                const auto destinationBytes = destination.getShape()[0] * destination.getShape()[1] *
                                              vectorElementBytes(destination.getElementType());
                const bool disjoint = *sourceAddress + sourceBytes <= *destinationAddress ||
                                      *destinationAddress + destinationBytes <= *sourceAddress;
                const bool narrowingAlias = (quantizedConversion || destination.getElementType().isF16() || toBf16) &&
                                            *sourceAddress == *destinationAddress;
                if (!disjoint && !narrowingAlias)
                    return reject("A1 conversion requires disjoint buffers or exact-alias FP32 narrowing.");
            }
        }
        if (auto event = dyn_cast_or_null<EventAttr>(op->getAttr("event_id")))
            if (static_cast<unsigned>(event.getEvent()) == kA1ReservedEventId)
                return reject("A1 event ID 7 is reserved for ISA helpers.");
        for (NamedAttribute attribute : op->getAttrs())
            if (auto pipe = dyn_cast<PipeAttr>(attribute.getValue()))
                if (static_cast<unsigned>(pipe.getPipe()) > static_cast<unsigned>(PIPE::PIPE_ALL) ||
                    (isa<SetFlagOp, WaitFlagOp>(op) && pipe.getPipe() == PIPE::PIPE_ALL))
                    return reject("A1 requires local supported pipelines; FIX and cross-core paths are unavailable.");
        return WalkResult::advance();
    });
    return result.wasInterrupted() ? failure() : success();
}
