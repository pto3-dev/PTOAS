// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
//===- TFillPad.cpp - Tensor TFillPad op lowering --------------------------------===//
//===----------------------------------------------------------------------===//

#include "../PTOToEmitCEmitters.h"
#include "TensorInternal.h"
#include "PTO/Support/A1Target.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include <optional>

using namespace mlir;
using namespace mlir::pto;

#define DEBUG_TYPE "pto-emitc"

namespace mlir {
namespace pto {

// Shared verifier exception is A1-only. It establishes the exact physical
// pair; A1TargetValidation proves the setter range and descriptor ownership.
static bool isA1MatZeroTailFillTypes(Operation* op, pto::TileBufType src, pto::TileBufType dst,
                                    Value destination = {}) {
  const auto storage = [](pto::TileBufType type) {
    const auto space = type ? dyn_cast_or_null<pto::AddressSpaceAttr>(type.getMemorySpace()) : pto::AddressSpaceAttr{};
    return space && space.getAddressSpace() == pto::AddressSpace::MAT && type.getElementType().isF16() &&
        type.getShape().size() == 2 && (type.getShape()[0] == 64 || type.getShape()[0] == 128) && type.getShape()[1] == 128 &&
        type.getBLayoutValueI32() == static_cast<int32_t>(pto::BLayout::ColMajor) &&
        type.getSLayoutValueI32() == static_cast<int32_t>(pto::SLayout::RowMajor) &&
        type.getSFractalSizeI32() == 512 && type.getCompactModeI32() == 0;
  };
  if (!pto::isTargetArchA1(op) || !storage(src) || !storage(dst) || src.getShape() != dst.getShape()) return false;
  bool fullDestination = dst.getValidShape() == dst.getShape();
  if (!fullDestination && destination) {
    auto alloc = destination.getDefiningOp<pto::AllocTileOp>();
    const auto valid = dst.getValidShape();
    fullDestination = alloc && valid.size() == 2;
    for (unsigned axis = 0; fullDestination && axis < 2; ++axis) {
      std::optional<int64_t> extent = valid[axis];
      if (ShapedType::isDynamic(valid[axis])) {
        Value operand = axis == 0 ? alloc.getValidRow() : alloc.getValidCol();
        extent = operand ? mlir::getConstantIntValue(operand) : std::nullopt;
      }
      fullDestination = extent.value_or(-1) == dst.getShape()[axis];
    }
  }
  return src.getValidShape().size() == 2 &&
      ShapedType::isDynamic(src.getValidShape()[0]) && ShapedType::isDynamic(src.getValidShape()[1]) &&
      src.getPadValueI32() == static_cast<int32_t>(pto::PadValue::Null) &&
      fullDestination && dst.getPadValueI32() == static_cast<int32_t>(pto::PadValue::Zero);
}

struct PTOFillPadToEmitC : public OpConversionPattern<pto::TFillPadOp> {
  using OpConversionPattern<pto::TFillPadOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pto::TFillPadOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto *ctx = rewriter.getContext();

    Value src = adaptor.getSrc();
    Value dst = adaptor.getDst();

    // Type/architecture classification survives operand conversion. All
    // ownership, mutable metadata and row bounds were proved before conversion.
    if (isA1MatZeroTailFillTypes(op.getOperation(), dyn_cast<TileBufType>(op.getSrc().getType()),
                                dyn_cast<TileBufType>(op.getDst().getType()))) {
      if (!adaptor.getTmp()) return op.emitOpError("A1 Mat zero-tail lowering requires planned tmp");
      auto args = rewriter.getArrayAttr({emitc::OpaqueAttr::get(ctx, "pto::PadValue::Zero")});
      rewriter.create<emitc::CallOpaqueOp>(loc, TypeRange{}, "TFILLPAD", ArrayAttr{}, args,
                                          ValueRange{dst, src, adaptor.getTmp()});
      rewriter.eraseOp(op);
      return success();
    }
    auto loweringKind = pto::inferTFillPadLoweringKindAfterMemoryPlanning(op);
    if (failed(loweringKind)) {
      op.emitOpError(
          "cannot infer a supported lowering; expand and in-place forms "
          "require loc=vec, statically comparable physical shapes, and "
          "resolved planned addresses");
      return failure();
    }

    auto padValueTok = [](pto::PadValue mode) -> StringRef {
      switch (mode) {
      case pto::PadValue::Null:
        return "pto::PadValue::Null";
      case pto::PadValue::Zero:
        return "pto::PadValue::Zero";
      case pto::PadValue::Max:
        return "pto::PadValue::Max";
      case pto::PadValue::Min:
        return "pto::PadValue::Min";
      }
      llvm_unreachable("unknown PadValue");
    };

    ArrayAttr templateArgs{};
    if (auto padValueAttr = op.getPadValueAttr()) {
      // The verifier only accepts explicit padValue for loc=mat tile-form
      // tfillpad, so lowering can trust the preserved semantic contract.
      templateArgs = rewriter.getArrayAttr(
          {emitc::OpaqueAttr::get(ctx, padValueTok(padValueAttr.getValue()))});
    } else if (*loweringKind != pto::TFillPadLoweringKind::Normal) {
      templateArgs = rewriter.getArrayAttr(
          {emitc::OpaqueAttr::get(ctx, getTFillPadModeToken(*loweringKind))});
    }

    rewriter.create<emitc::CallOpaqueOp>(
        loc, TypeRange{}, "TFILLPAD",
        /*args=*/ArrayAttr{}, /*templateArgs=*/templateArgs,
        /*operands=*/ValueRange{dst, src});

    rewriter.eraseOp(op);
    return success();
  }
};

void populateTensorTFillPadPatterns(RewritePatternSet &patterns,
                        TypeConverter &typeConverter, MLIRContext *ctx) {
  patterns.add<PTOFillPadToEmitC>(typeConverter, ctx);
}

} // namespace pto
} // namespace mlir
