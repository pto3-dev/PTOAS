// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Included by PTO.cpp as part of the PTO IR implementation translation unit.

static LogicalResult verifyTExtractA2A3Acc(TExtractOp op,
                                           const TExtractCommon &c) {
  if (*c.dstSpace != pto::AddressSpace::MAT) {
    return op.emitOpError("expects A2/A3 acc-source textract dst to use loc=mat");
  }
  if (c.srcTb.getBLayoutValueI32() != static_cast<int32_t>(pto::BLayout::ColMajor) ||
      c.srcTb.getSLayoutValueI32() != static_cast<int32_t>(pto::SLayout::RowMajor)) {
    return op.emitOpError("expects A2/A3 acc-source textract src to use blayout=col_major and slayout=row_major");
  }
  if (c.dstTb.getBLayoutValueI32() != static_cast<int32_t>(pto::BLayout::ColMajor) ||
      c.dstTb.getSLayoutValueI32() != static_cast<int32_t>(pto::SLayout::RowMajor)) {
    return op.emitOpError("expects A2/A3 acc-source textract dst to use blayout=col_major and slayout=row_major");
  }
  if (c.dstTb.getSFractalSizeI32() != mlir::pto::kValue512) {
      return op.emitOpError("expects A2/A3 acc-source textract dst fractal size to be 512");
  }
  const bool hasFp = static_cast<bool>(op.getFp());
  const bool hasPreQuantScalar = static_cast<bool>(op.getPreQuantScalar());
  if (hasFp || hasPreQuantScalar) {
    if (!isA2A3AccQuantExtractTypePair(c.srcElem, c.dstElem)) {
      return op.emitOpError(
          "expects A2/A3 acc preQuantScalar textract element types to be "
          "(src=f32,dst=i8) or (src=i32,dst=i8/f16/i16)");
    }
  } else if (!isA2A3AccCastExtractTypePair(c.srcElem, c.dstElem)) {
    return op.emitOpError(
        "expects A2/A3 acc textract element types to be src=f32, dst=f16/bf16");
  }
  return success();
}

static LogicalResult verifyTExtractA2A3Mat(TExtractOp op,
                                           const TExtractCommon &c) {
  if (*c.srcSpace != pto::AddressSpace::MAT) {
    return op.emitOpError("expects A2/A3 textract src to use loc=mat, loc=acc, or loc=vec");
  }
  if (*c.dstSpace != pto::AddressSpace::LEFT &&
      *c.dstSpace != pto::AddressSpace::RIGHT) {
    return op.emitOpError("expects A2/A3 textract dst to use loc=left, loc=right, loc=mat, or loc=vec");
  }
  if (!hasMatExtractSourceLayoutA2A3(c.srcTb)) {
    return op.emitOpError("expects A2/A3 textract src to use a supported mat blayout/slayout combination");
  }
  if (*c.dstSpace == pto::AddressSpace::LEFT) {
    if (c.dstTb.getBLayoutValueI32() != static_cast<int32_t>(pto::BLayout::RowMajor) ||
        c.dstTb.getSLayoutValueI32() != static_cast<int32_t>(pto::SLayout::RowMajor)) {
      return op.emitOpError("expects A2/A3 left dst to use row_major blayout and row_major slayout");
    }
  } else {
    if (c.dstTb.getBLayoutValueI32() != static_cast<int32_t>(pto::BLayout::RowMajor) ||
        c.dstTb.getSLayoutValueI32() != static_cast<int32_t>(pto::SLayout::ColMajor)) {
      return op.emitOpError("expects A2/A3 right dst to use row_major blayout and col_major slayout");
    }
  }
  return success();
}

static bool isConvTileExtractElem(Type ty) {
  if (ty.isF16() || ty.isBF16() || ty.isF32()) {
    return true;
  }
  if (auto intTy = dyn_cast<IntegerType>(ty)) {
    unsigned width = intTy.getWidth();
    return width == 8 || width == 16 || width == 32;
  }
  return false;
}

static LogicalResult verifyConvTileTExtractLayouts(TExtractOp op) {
  Type srcTy = op.getSrc().getType();
  Type dstTy = op.getDst().getType();
  auto srcCT = dyn_cast<pto::ConvTileBufType>(srcTy);
  auto srcSpace = getPTOMemorySpaceEnum(srcTy);
  auto dstSpace = getPTOMemorySpaceEnum(dstTy);
  if (!srcSpace || *srcSpace != pto::AddressSpace::MAT) {
    return op.emitOpError("expects convtile textract src to use loc=mat");
  }
  if (!dstSpace || *dstSpace != pto::AddressSpace::RIGHT) {
    return op.emitOpError("expects convtile textract dst to use loc=right");
  }
  auto srcLayout = dyn_cast_or_null<pto::ConvLayoutAttr>(srcCT.getLayout());
  if (!srcLayout ||
      (srcLayout.getValue() != pto::ConvLayout::FRACTAL_Z &&
       srcLayout.getValue() != pto::ConvLayout::FRACTAL_Z_3D)) {
    return op.emitOpError(
        "expects convtile textract src to use layout=FRACTAL_Z or FRACTAL_Z_3D");
  }
  auto dstTb = dyn_cast<pto::TileBufType>(dstTy);
  if (!dstTb ||
      dstTb.getBLayoutValueI32() !=
          static_cast<int32_t>(pto::BLayout::RowMajor) ||
      dstTb.getSLayoutValueI32() !=
          static_cast<int32_t>(pto::SLayout::ColMajor)) {
    return op.emitOpError(
        "expects convtile textract dst to use blayout=row_major and slayout=col_major");
  }
  return success();
}

static LogicalResult verifyConvTileTExtractElems(TExtractOp op) {
  Type srcElem = getElemTy(op.getSrc().getType());
  Type dstElem = getElemTy(op.getDst().getType());
  if (!srcElem || !dstElem || srcElem != dstElem) {
    return op.emitOpError(
        "expects convtile textract src and dst to have the same element type");
  }
  // A2/A3's TEXTRACT_CONVTILE_IMPL only accepts int8/half/bfloat16/float;
  // the wider i16/i32 forms are A5-only (a5/TExtractCommon.hpp).
  const bool isA5 = getVerifierTargetArch(op.getOperation()) ==
                    VerifierTargetArch::A5;
  if (!isConvTileExtractElem(srcElem) ||
      (!isA5 && (srcElem.isInteger(16) || srcElem.isInteger(32)))) {
    return op.emitOpError(
        "expects convtile textract element type to be i8/i16/i32/f16/bf16/f32");
  }
  return success();
}

static LogicalResult verifyConvTileTExtractShape(TExtractOp op) {
  auto srcCT = dyn_cast<pto::ConvTileBufType>(op.getSrc().getType());
  auto srcLayout = dyn_cast_or_null<pto::ConvLayoutAttr>(srcCT.getLayout());
  const bool isFractalZ =
      srcLayout && srcLayout.getValue() == pto::ConvLayout::FRACTAL_Z;
  const bool isFractalZ3D =
      srcLayout && srcLayout.getValue() == pto::ConvLayout::FRACTAL_Z_3D;
  if (!isFractalZ && !isFractalZ3D) {
    return success();
  }
  // Mirrors the runtime TEXTRACT_CONVTILE_IMPL: a rank-4 FRACTAL_Z or
  // FRACTAL_Z_3D conv tile is [C1HW, N/16, 16, C0] and must end in the
  // static [16, c0] minor dims, a rank-5 FRACTAL_Z one is [C1, H, W, N, C0]
  // and only the trailing c0 is fixed, where c0 = 32 / sizeof(element); see
  // convC0ForElemBytes for why the c0 lookup is not a literal division.
  // Rank is checked before indexing.
  ArrayRef<int64_t> shape = srcCT.getShape();
  if (shape.size() != 4 && !(isFractalZ && shape.size() == 5)) {
    return op.emitOpError()
           << "expects convtile textract "
           << stringifyConvLayout(srcLayout.getValue()) << " src rank to be 4"
           << (isFractalZ ? " or 5" : "") << ", got " << shape.size();
  }
  const int64_t elemBytes = getPTOStorageElemByteSize(srcCT.getElementType());
  const std::optional<int64_t> c0 = mlir::pto::convC0ForElemBytes(elemBytes);
  if (!c0) {
    return op.emitOpError() << "expects convtile textract src element type to "
                               "have a known storage size";
  }
  if (shape.size() == 4) {
    if (shape[2] != 16 || shape[3] != *c0) {
      return op.emitOpError()
             << "expects convtile textract "
             << stringifyConvLayout(srcLayout.getValue())
             << " src trailing dims to be [16, " << *c0 << "]";
    }
  } else if (shape.back() != *c0) {
    return op.emitOpError()
           << "expects convtile textract rank-5 FRACTAL_Z src trailing dim to "
              "be "
           << *c0;
  }
  return success();
}

static LogicalResult verifyConvTileTExtractCoverage(TExtractOp op);
static LogicalResult verifyConvTileTExtract(TExtractOp op,
                                            bool allowLowPrecision) {
  Type srcTy = op.getSrc().getType();
  Type dstTy = op.getDst().getType();
  const bool hasFp = static_cast<bool>(op.getFp());
  const bool hasPreQuantScalar = static_cast<bool>(op.getPreQuantScalar());
  const bool hasRelu = op.getReluPreMode() != pto::ReluPreMode::NoRelu;
  if (failed(verifyTileLikeCommon(op, srcTy, "src",
                                  /*allowLowPrecision=*/allowLowPrecision)) ||
      failed(verifyTileBufCommon(op, dstTy, "dst",
                                 /*allowLowPrecision=*/allowLowPrecision)) ||
      failed(verifyNonNegativeIndexRowCol(
          *op.getOperation(), op.getIndexRow(), op.getIndexCol(),
          /*includeIndexAndIntOpsInConstFold=*/hasFp)) ||
      failed(verifyConvTileTExtractShape(op)) ||
      failed(verifyConvTileTExtractCoverage(op))) {
    return failure();
  }
  if (hasFp || hasPreQuantScalar || hasRelu || op.getAccToVecModeAttr()) {
    return op.emitOpError("expects convtile textract to use the base form");
  }
  if (failed(verifyConvTileTExtractLayouts(op)) ||
      failed(verifyConvTileTExtractElems(op))) {
    return failure();
  }
  return success();
}

// Verify the textract window stays within the source capacity and that
// constant indices are aligned. The capacity formulas were validated on
// real hardware (probe P-a: indexRow=32, K=64 → bit-exact golden match).
// Misalignment does not corrupt data — the runtime truncates sub-fractal
// offsets via >>4 / >>5 (probe P-c: indexCol=8 behaved identically to 0) —
// but silently dropping the offset is a semantic trap worth catching.
// K/N totals of a FRACTAL_Z / FRACTAL_Z_3D conv tile, derived from the
// runtime's address math (probe-validated). Returns false when the shape
// is not one of the supported fractal loadings.
static bool convTileExtractCapacity(pto::ConvTileBufType srcCT,
                                    pto::ConvLayout layoutVal,
                                    int64_t &kTotal, int64_t &nTotal) {
  ArrayRef<int64_t> shape = srcCT.getShape();
  if (shape.size() == 4) {
    nTotal = shape[1] * shape[2];
    kTotal = shape[0] * shape[3];
    return true;
  }
  if (shape.size() == 5 && layoutVal == pto::ConvLayout::FRACTAL_Z) {
    nTotal = shape[3];
    kTotal = shape[0] * shape[1] * shape[2] * shape[4];
    return true;
  }
  return false;
}

static LogicalResult verifyConvTileTExtractCoverage(TExtractOp op) {
  auto srcCT = dyn_cast<pto::ConvTileBufType>(op.getSrc().getType());
  auto srcLayout = dyn_cast_or_null<pto::ConvLayoutAttr>(srcCT.getLayout());
  if (!srcLayout) return success();
  auto layoutVal = srcLayout.getValue();
  if (layoutVal != pto::ConvLayout::FRACTAL_Z &&
      layoutVal != pto::ConvLayout::FRACTAL_Z_3D) {
    return success();
  }
  auto dstTB = dyn_cast<pto::TileBufType>(op.getDst().getType());
  if (!dstTB) return success();
  auto valid = dstTB.getValidShape();
  if (valid.size() != 2 || valid[0] < 0 || valid[1] < 0) return success();
  const int64_t dstRows = valid[0];
  const int64_t dstCols = valid[1];

  const int64_t elemBytes = getPTOStorageElemByteSize(srcCT.getElementType());
  const auto c0 = mlir::pto::convC0ForElemBytes(elemBytes);
  if (!c0) return success();

  int64_t kTotal = 0, nTotal = 0;
  if (!convTileExtractCapacity(srcCT, layoutVal, kTotal, nTotal)) {
    return success();
  }

  auto idxRow = mlir::getConstantIntValue(op.getIndexRow());
  auto idxCol = mlir::getConstantIntValue(op.getIndexCol());
  if (idxCol) {
    if (*idxCol % 16 != 0) {
      return op.emitOpError()
             << "textract indexCol " << *idxCol
             << " is not aligned to 16; the runtime silently truncates the sub-fractal offset";
    }
    if (*idxCol + dstCols > nTotal) {
      return op.emitOpError()
             << "textract indexCol " << *idxCol << " + dstCols " << dstCols
             << " exceeds N capacity " << nTotal;
    }
  }
  if (idxRow) {
    if (*idxRow % *c0 != 0) {
      return op.emitOpError()
             << "textract indexRow " << *idxRow
             << " is not aligned to c0=" << *c0
             << "; the runtime silently truncates the offset";
    }
    if (*idxRow + dstRows > kTotal) {
      return op.emitOpError()
             << "textract indexRow " << *idxRow << " + dstRows " << dstRows
             << " exceeds K capacity " << kTotal;
    }
  }
  return success();
}

static LogicalResult verifyTExtractA2A3(TExtractOp op) {

  auto common = verifyTExtractCommon(op, /*allowLowPrecision=*/false);
  if (failed(common)) {
    return failure();
  }
  const TExtractCommon &c = *common;
  const bool hasFp = static_cast<bool>(op.getFp());
  const bool hasPreQuantScalar = static_cast<bool>(op.getPreQuantScalar());
  const bool hasRelu = op.getReluPreMode() != pto::ReluPreMode::NoRelu;
  if (!isA2A3ExtractElemType(c.dstElem) && !(hasFp && c.dstElem.isInteger(mlir::pto::kValue16))) {
      return op.emitOpError("expects A2/A3 textract element type to be i8/f16/bf16/f32");
  }
  if (failed(verifyTExtractFpFormLoc(op, c.srcSpace))) {
    return failure();
  }
  if (op.getAccToVecModeAttr()) {
    return op.emitOpError("expects accToVecMode only on A5 acc->vec textract forms");
  }
  if (c.srcSpace && c.dstSpace && *c.srcSpace == pto::AddressSpace::VEC &&
      *c.dstSpace == pto::AddressSpace::VEC) {
    if (hasPreQuantScalar || hasRelu) {
      return op.emitOpError("expects vec->vec textract to use the base form without preQuantScalar or reluPreMode");
    }
    return success();
  }
  if (!c.srcSpace || !c.dstSpace) {
    return op.emitOpError("expects src and dst to have explicit loc");
  }
  if (*c.srcSpace == pto::AddressSpace::ACC) {
    return verifyTExtractA2A3Acc(op, c);
  }
  return verifyTExtractA2A3Mat(op, c);
}

static bool isTExtractA5SupportedPair(pto::AddressSpace srcSpace,
                                      pto::AddressSpace dstSpace) {
  return (srcSpace == pto::AddressSpace::MAT &&
          (dstSpace == pto::AddressSpace::LEFT ||
           dstSpace == pto::AddressSpace::RIGHT ||
           dstSpace == pto::AddressSpace::SCALING)) ||
         (srcSpace == pto::AddressSpace::VEC &&
          (dstSpace == pto::AddressSpace::MAT ||
           dstSpace == pto::AddressSpace::VEC)) ||
         (srcSpace == pto::AddressSpace::ACC &&
          (dstSpace == pto::AddressSpace::MAT ||
           dstSpace == pto::AddressSpace::VEC));
}

static LogicalResult verifyTExtractA5Mat(TExtractOp op,
                                         const TExtractCommon &c) {
  const bool hasPreQuantScalar = static_cast<bool>(op.getPreQuantScalar());
  const bool hasRelu = op.getReluPreMode() != pto::ReluPreMode::NoRelu;
  if (hasPreQuantScalar || hasRelu) {
    return op.emitOpError("expects mat-source textract to use the base form without preQuantScalar or reluPreMode");
  }
  if (!hasMatExtractSourceLayoutA5(c.srcTb, *c.dstSpace)) {
    return op.emitOpError("expects A5 textract src to use a supported mat blayout/slayout combination");
  }
  if (*c.dstSpace == pto::AddressSpace::LEFT) {
    if (c.dstTb.getBLayoutValueI32() != static_cast<int32_t>(pto::BLayout::ColMajor) ||
        c.dstTb.getSLayoutValueI32() != static_cast<int32_t>(pto::SLayout::RowMajor)) {
      return op.emitOpError("expects A5 left dst to use col_major blayout and row_major slayout");
    }
  } else if (*c.dstSpace == pto::AddressSpace::RIGHT) {
    if (c.dstTb.getBLayoutValueI32() != static_cast<int32_t>(pto::BLayout::RowMajor) ||
        c.dstTb.getSLayoutValueI32() != static_cast<int32_t>(pto::SLayout::ColMajor)) {
      return op.emitOpError("expects A5 right dst to use row_major blayout and col_major slayout");
    }
  }
  return success();
}

static LogicalResult verifyTExtractA5Acc(TExtractOp op,
                                         const TExtractCommon &c) {
  if (c.srcTb.getBLayoutValueI32() != static_cast<int32_t>(pto::BLayout::ColMajor) ||
      c.srcTb.getSLayoutValueI32() != static_cast<int32_t>(pto::SLayout::RowMajor)) {
    return op.emitOpError("expects A5 acc-source textract src to use blayout=col_major and slayout=row_major");
  }
  if (*c.dstSpace == pto::AddressSpace::MAT) {
    if (c.dstTb.getBLayoutValueI32() != static_cast<int32_t>(pto::BLayout::ColMajor) ||
        c.dstTb.getSLayoutValueI32() != static_cast<int32_t>(pto::SLayout::RowMajor)) {
      return op.emitOpError("expects A5 acc-source textract dst to use blayout=col_major and slayout=row_major");
    }
  } else {
    if (!isRowMajorNoneBoxND(c.dstTb)) {
      return op.emitOpError("expects A5 acc->vec textract dst to use ND layout (blayout=row_major, slayout=none_box)");
    }
  }
  const bool hasFp = static_cast<bool>(op.getFp());
  const bool hasPreQuantScalar = static_cast<bool>(op.getPreQuantScalar());
  if (hasFp || hasPreQuantScalar) {
    if (!isA5AccQuantExtractTypePair(c.srcElem, c.dstElem)) {
      return op.emitOpError(
          "expects A5 acc preQuantScalar textract element types to be "
          "(src=f32,dst=i8/fp8/f16/bf16/f32) or (src=i32,dst=i8/f16/bf16)");
    }
  } else if (!isA5AccCastExtractTypePair(c.srcElem, c.dstElem)) {
    return op.emitOpError(
        "expects A5 acc textract element types to be "
        "(src=f32,dst=f16/bf16/f32) or (src=i32,dst=i32)");
  }
  return success();
}

static LogicalResult verifyTExtractA5(TExtractOp op) {

  auto common = verifyTExtractCommon(op, /*allowLowPrecision=*/true);
  if (failed(common)) {
    return failure();
  }
  const TExtractCommon &c = *common;
  const bool hasPreQuantScalar = static_cast<bool>(op.getPreQuantScalar());
  const bool hasRelu = op.getReluPreMode() != pto::ReluPreMode::NoRelu;
  if (!isA5ExtractElemType(c.dstElem)) {
    return op.emitOpError("expects A5 textract element type to be an fp8/f16/bf16/f32 or int8 family type");
  }
  if (failed(verifyTExtractFpFormLoc(op, c.srcSpace))) {
    return failure();
  }
  if (op.getAccToVecModeAttr() &&
      (!c.srcSpace || !c.dstSpace || *c.srcSpace != pto::AddressSpace::ACC ||
       *c.dstSpace != pto::AddressSpace::VEC)) {
    return op.emitOpError("expects accToVecMode only on A5 acc->vec textract forms");
  }
  if (!c.srcSpace || !c.dstSpace) {
    return op.emitOpError("expects src and dst to have explicit loc");
  }
  if (!isTExtractA5SupportedPair(*c.srcSpace, *c.dstSpace)) {
    return op.emitOpError("expects A5 textract to use a supported src/dst loc pair");
  }
  if (*c.srcSpace == pto::AddressSpace::MAT) {
    return verifyTExtractA5Mat(op, c);
  }
  if (*c.srcSpace == pto::AddressSpace::VEC &&
      *c.dstSpace == pto::AddressSpace::VEC) {
    if (hasPreQuantScalar || hasRelu) {
      return op.emitOpError("expects vec-source textract to use the base form without preQuantScalar or reluPreMode");
    }
    if (!isRowMajorNoneBoxND(c.srcTb) || !isRowMajorNoneBoxND(c.dstTb)) {
      return op.emitOpError(
          "expects A5 vec->vec textract src/dst to use ND layout "
          "(blayout=row_major, slayout=none_box)");
    }
    return success();
  }
  if (*c.srcSpace == pto::AddressSpace::ACC) {
    return verifyTExtractA5Acc(op, c);
  }
  return success();
}

static bool hasA1FullExtractExtent(Value value, pto::TileBufType tile) {
  if (tile.getShape().size() != 2 || tile.getValidShape().size() != 2)
    return false;
  auto allocation = value.getDefiningOp<pto::AllocTileOp>();
  for (unsigned axis = 0; axis < 2; ++axis) {
    std::optional<int64_t> valid = tile.getValidShape()[axis];
    if (ShapedType::isDynamic(*valid)) {
      if (!allocation)
        return false;
      auto extent = axis == 0 ? allocation.getValidRow() : allocation.getValidCol();
      valid = extent ? mlir::getConstantIntValue(extent) : std::nullopt;
    }
    if (!valid || *valid != tile.getShape()[axis])
      return false;
  }
  return true;
}

static LogicalResult verifyTExtractA1(TExtractOp op) {
  auto source = dyn_cast<pto::TileBufType>(op.getSrc().getType());
  auto target = dyn_cast<pto::TileBufType>(op.getDst().getType());
  auto srcSpace = getPTOMemorySpaceEnum(op.getSrc().getType());
  auto dstSpace = getPTOMemorySpaceEnum(op.getDst().getType());
  if (source && target && srcSpace == pto::AddressSpace::VEC &&
      dstSpace == pto::AddressSpace::VEC) {
    // A1-only raw NZ row packing. Keep ordinary ND and non-A1 paths unchanged.
    const bool rawNZ = source.getShape().size() == 2 && source.getShape()[0] == 16 &&
        source.getShape()[1] >= 16 && (source.getShape()[1] <= (source.getElementType().isF32() ? 128 : 512) || (source.getElementType().isF16() && source.getShape()[1] == 768)) &&
        source.getShape()[1] % 16 == 0 &&
        (source.getElementType().isInteger(32) || source.getElementType().isF16() || source.getElementType().isF32()) &&
        source.getBLayoutValueI32() == static_cast<int32_t>(pto::BLayout::ColMajor) &&
        source.getSLayoutValueI32() == static_cast<int32_t>(pto::SLayout::RowMajor) &&
        source.getSFractalSizeI32() == (source.getElementType().isF16() ? 512 : 1024) && source.getCompactModeI32() == 0;
    if (rawNZ) {
      const bool rowCount = target.getShape().size() == 2 && (source.getElementType().isF32()
          ? target.getShape()[0] >= 1 && target.getShape()[0] <= 16 : target.getShape()[0] == 1);
      if (!rowCount ||
          target.getShape()[1] != source.getShape()[1] || target.getElementType() != source.getElementType() ||
          !isRowMajorNoneBoxND(target) || target.getSFractalSizeI32() != 512 ||
          target.getCompactModeI32() != 0 || !hasA1FullExtractExtent(op.getSrc(), source) ||
          !hasA1FullExtractExtent(op.getDst(), target) || op.getFp() || op.getPreQuantScalar() ||
          op.getAccToVecModeAttr() || op.getReluPreMode() != pto::ReluPreMode::NoRelu)
        return op.emitOpError("A1 raw NZ row extraction requires full INT32 NZ16xN to ND1xN without fused modes.");
      auto row = mlir::getConstantIntValue(op.getIndexRow());
      auto col = mlir::getConstantIntValue(op.getIndexCol());
      if ((row && (*row < 0 || *row > 16 - target.getShape()[0])) || !col || *col != 0)
        return op.emitOpError(source.getElementType().isF32()
            ? "A1 FP32 raw NZ row window must fit16 rows at column0."
            : "A1 raw NZ row extraction requires lane0..15 and column0.");
      return verifyNonNegativeIndexRowCol(*op.getOperation(), op.getIndexRow(), op.getIndexCol(),
                                         /*includeIndexAndIntOpsInConstFold=*/true);
    }
    if (source.getShape().size() != 2 || target.getShape().size() != 2 ||
        source.getElementType() != target.getElementType() ||
        (!source.getElementType().isF16() && !source.getElementType().isF32()) ||
        !isRowMajorNoneBoxND(source) || !isRowMajorNoneBoxND(target) ||
        !hasA1FullExtractExtent(op.getSrc(), source) || !hasA1FullExtractExtent(op.getDst(), target) ||
        target.getShape()[0] <= 0 || target.getShape()[1] <= 0 ||
        target.getShape()[0] > source.getShape()[0] || target.getShape()[1] > source.getShape()[1] ||
        op.getFp() || op.getPreQuantScalar() || op.getAccToVecModeAttr() ||
        op.getReluPreMode() != pto::ReluPreMode::NoRelu)
      return op.emitOpError("A1 Vec extract requires matching full FP16/FP32 ND tiles without fused modes.");
    const int64_t block = source.getElementType().isF16() ? 16 : 8;
    if (source.getShape()[1] % block || target.getShape()[1] % block)
      return op.emitOpError("A1 Vec extract requires 32-byte-aligned physical rows.");
    auto row = mlir::getConstantIntValue(op.getIndexRow());
    auto col = mlir::getConstantIntValue(op.getIndexCol());
    if ((row && (*row < 0 || *row > 65535 || *row > source.getShape()[0] - target.getShape()[0])) ||
        (col && (*col < 0 || *col > 65535 || *col % block ||
                 *col > source.getShape()[1] - target.getShape()[1])))
      return op.emitOpError("A1 Vec extract offsets must be aligned, in bounds and fit uint16.");
    return verifyNonNegativeIndexRowCol(*op.getOperation(), op.getIndexRow(), op.getIndexCol(),
                                       /*includeIndexAndIntOpsInConstFold=*/true);
  }
  if (source && target && srcSpace == pto::AddressSpace::MAT) {
    const bool left = dstSpace == pto::AddressSpace::LEFT;
    const auto longKRow = mlir::getConstantIntValue(op.getIndexRow());
    const auto longKCol = mlir::getConstantIntValue(op.getIndexCol());
    // The single-column-fractal SRow Mat carrier uses native transpose=true.
    // All other A1 extract profiles, and every non-A1 verifier, stay unchanged.
    const bool longKRight = dstSpace == pto::AddressSpace::RIGHT &&
        source.getElementType().isF16() && target.getElementType().isF16() &&
        source.getShape().size() == 2 && target.getShape().size() == 2 &&
        source.getShape()[0] == 1024 && source.getShape()[1] == 16 &&
        target.getShape() == source.getShape() &&
        hasA1FullExtractExtent(op.getSrc(), source) && hasA1FullExtractExtent(op.getDst(), target) &&
        (source.getBLayoutValueI32() == static_cast<int32_t>(pto::BLayout::RowMajor) ||
         source.getBLayoutValueI32() == static_cast<int32_t>(pto::BLayout::ColMajor)) &&
        source.getSLayoutValueI32() == static_cast<int32_t>(pto::SLayout::RowMajor) &&
        target.getBLayoutValueI32() == static_cast<int32_t>(pto::BLayout::RowMajor) &&
        target.getSLayoutValueI32() == static_cast<int32_t>(pto::SLayout::ColMajor) &&
        source.getSFractalSizeI32() == 512 && target.getSFractalSizeI32() == 512 &&
        longKRow && longKCol && *longKRow == 0 && *longKCol == 0;
    if ((!left && dstSpace != pto::AddressSpace::RIGHT) ||
        source.getShape().size() != 2 || target.getShape().size() != 2 ||
        (left ? (source.getShape()[0] != target.getShape()[0] ||
                 source.getValidShape()[0] != target.getValidShape()[0] ||
                 target.getShape()[1] > source.getShape()[1])
              : (source.getShape()[1] != target.getShape()[1] ||
                 source.getValidShape()[1] != target.getValidShape()[1] ||
                 target.getShape()[0] > source.getShape()[0])) ||
        source.getElementType() != target.getElementType() ||
        (!source.getElementType().isF16() && !source.getElementType().isInteger(8)) ||
        target.getBLayoutValueI32() != static_cast<int32_t>(pto::BLayout::RowMajor) ||
        target.getSLayoutValueI32() != static_cast<int32_t>(left ? pto::SLayout::RowMajor :
                                                                  pto::SLayout::ColMajor) ||
        (source.getSLayoutValueI32() != target.getSLayoutValueI32() && !longKRight) ||
        op.getFp() || op.getPreQuantScalar() || op.getAccToVecModeAttr() ||
        op.getReluPreMode() != pto::ReluPreMode::NoRelu)
      return op.emitOpError("A1 Mat extract requires matching full ZZ Left or ZN Right.");
    auto row = mlir::getConstantIntValue(op.getIndexRow());
    auto col = mlir::getConstantIntValue(op.getIndexCol());
    const int64_t block = source.getElementType().isInteger(8) ? 32 : 16;
    const auto offset = left ? col : row;
    const auto other = left ? row : col;
    const auto limit = left ? source.getShape()[1] - target.getShape()[1]
                            : source.getShape()[0] - target.getShape()[0];
    if ((other && *other != 0) || (offset && (*offset < 0 || *offset % block != 0 || *offset > limit)))
      return op.emitOpError("A1 Mat extract requires bounded aligned K slices into ZZ Left or ZN Right.");
    return verifyNonNegativeIndexRowCol(*op.getOperation(), op.getIndexRow(), op.getIndexCol(),
                                       /*includeIndexAndIntOpsInConstFold=*/true);
  }
  if (!source || !target || srcSpace != pto::AddressSpace::ACC || dstSpace != pto::AddressSpace::VEC ||
      source.getShape().size() != 2 || target.getShape().size() != 2 ||
      target.getShape()[0] != source.getShape()[0] || target.getShape()[1] != 16 ||
      target.getValidShape()[0] != source.getValidShape()[0] ||
      source.getElementType() != target.getElementType() ||
      (!source.getElementType().isF32() && !source.getElementType().isInteger(32)) ||
      source.getBLayoutValueI32() != static_cast<int32_t>(pto::BLayout::ColMajor) ||
      source.getSLayoutValueI32() != static_cast<int32_t>(pto::SLayout::RowMajor) ||
      !isRowMajorNoneBoxND(target) || op.getFp() || op.getPreQuantScalar() ||
      op.getAccToVecModeAttr() || op.getReluPreMode() != pto::ReluPreMode::NoRelu)
    return op.emitOpError("A1 extract requires matching FP32/INT32 NZ Acc and full-height ND Mx16 Vec.");
  return verifyNonNegativeIndexRowCol(*op.getOperation(), op.getIndexRow(), op.getIndexCol(),
                                      /*includeIndexAndIntOpsInConstFold=*/true);
}

mlir::LogicalResult mlir::pto::TExtractOp::verify() {
  auto arch = getVerifierArchName(getOperation());
  if ((arch && arch->equals_insensitive("a1")) ||
      (!arch && getPTOParserTargetArch(getContext()) == PTOParserTargetArch::A1))
    return verifyTExtractA1(*this);
  if (isa<pto::ConvTileBufType>(getSrc().getType())) {
    const bool allowLowPrecision =
        getVerifierTargetArch(getOperation()) == VerifierTargetArch::A5;
    return verifyConvTileTExtract(*this, allowLowPrecision);
  }
  auto verifyA2A3 = [this]() -> LogicalResult { return verifyTExtractA2A3(*this); };
  auto verifyA5 = [this]() -> LogicalResult { return verifyTExtractA5(*this); };
  return dispatchVerifierByArch(getOperation(), verifyA2A3, verifyA5);
}
static bool isA5VectorPreQuantTypePair(Type srcElem, Type dstElem);
static bool isA2A3AccCastInsertTypePair(Type srcElem, Type dstElem) {
  return srcElem.isF32() && (dstElem.isF16() || dstElem.isBF16());
}

static bool isA2A3AccQuantInsertTypePair(Type srcElem, Type dstElem) {
  return isA2A3AccQuantTypePair(srcElem, dstElem);
}

static bool isColMajorRowMajorNZ(pto::TileBufType ty) {
  return ty.getBLayoutValueI32() != static_cast<int32_t>(pto::BLayout::RowMajor) &&
         ty.getSLayoutValueI32() == static_cast<int32_t>(pto::SLayout::RowMajor);
}

static bool isA5SupportedVecElemType(Type ty) {
  if (isPTOFloat8Type(ty) || isPTOHiFloat8Type(ty) || isPTOFloat4PackedType(ty)) {
    return true;
  }
  if (auto it = dyn_cast<IntegerType>(ty)) {
    return it.getWidth() == mlir::pto::kValue8 || it.getWidth() == mlir::pto::kValue32;
  }
  if (auto ft = dyn_cast<FloatType>(ty)) {
      return ft.getWidth() == mlir::pto::kValue8 || ft.isF16() || ft.isBF16() || ft.isF32();
  }
  return false;
}

static bool isA2A3VecInsertElemType(Type ty) {
    return ty.isInteger(mlir::pto::kValue8) || ty.isF16() || ty.isBF16() || ty.isF32();
}

using TInsertCommon = TileTransferCommon;

static FailureOr<TInsertCommon> verifyTInsertCommon(TInsertOp op,
                                                    bool allowLowPrecision) {
  return verifyTileTransferCommon(
      op, op.getSrc(), op.getDst(), op.getIndexRow(), op.getIndexCol(),
      allowLowPrecision, /*includeIndexAndIntOpsInConstFold=*/true,
      /*insert=*/true);
}
mlir::pto::PIPE mlir::pto::TExtractOp::getPipe() {
      // Align with pto-isa TEXTRACT op classes:
      //   - TEXTRACT_M2LR : MAT -> LEFT/RIGHT (and scaling-like targets) (MTE1)
      //   - TEXTRACT_V2M  : VEC -> MAT       (FIX)
      //   - TEXTRACT_A2M  : ACC -> MAT       (FIX)
      // For pure UB slices (VEC -> VEC), treat as vector pipe.
      auto getASFromType = [](Type ty)
          -> std::optional<::mlir::pto::AddressSpace> {
        if (auto tb = llvm::dyn_cast<::mlir::pto::TileBufType>(ty)) {
          if (auto as = llvm::dyn_cast_or_null<::mlir::pto::AddressSpaceAttr>(
                  tb.getMemorySpace()))
            return as.getAddressSpace();
          return std::nullopt;
        }
        if (auto ct = llvm::dyn_cast<::mlir::pto::ConvTileBufType>(ty)) {
          if (auto as = llvm::dyn_cast_or_null<::mlir::pto::AddressSpaceAttr>(
                  ct.getMemorySpace()))
            return as.getAddressSpace();
          return std::nullopt;
        }
        return std::nullopt;
      };

      auto sOpt = getASFromType(getSrc().getType());
      auto dOpt = getASFromType(getDst().getType());
      if (!sOpt.has_value() || !dOpt.has_value())
        return ::mlir::pto::PIPE::PIPE_V;

      const auto s = sOpt.value();
      const auto d = dOpt.value();
      if (s == ::mlir::pto::AddressSpace::ACC && d == ::mlir::pto::AddressSpace::VEC) {
        if (::mlir::pto::isTargetArchA1(getOperation()))
          return ::mlir::pto::PIPE::PIPE_V;
      }

      if (s == ::mlir::pto::AddressSpace::MAT &&
          (d == ::mlir::pto::AddressSpace::LEFT ||
           d == ::mlir::pto::AddressSpace::RIGHT ||
           d == ::mlir::pto::AddressSpace::BIAS ||
           d == ::mlir::pto::AddressSpace::SCALING)) {
        return ::mlir::pto::PIPE::PIPE_MTE1;
      }

      if ((s == ::mlir::pto::AddressSpace::VEC &&
           d == ::mlir::pto::AddressSpace::MAT) ||
          (s == ::mlir::pto::AddressSpace::ACC &&
           (d == ::mlir::pto::AddressSpace::MAT ||
            d == ::mlir::pto::AddressSpace::VEC))) {
        return ::mlir::pto::PIPE::PIPE_FIX;
      }

      if (s == ::mlir::pto::AddressSpace::VEC &&
          d == ::mlir::pto::AddressSpace::VEC) {
        return ::mlir::pto::PIPE::PIPE_V;
      }

      // Default to vector pipe for unmatched combinations.
      return ::mlir::pto::PIPE::PIPE_V;

}
