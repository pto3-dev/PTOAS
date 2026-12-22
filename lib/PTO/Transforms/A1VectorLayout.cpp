// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "PTO/Transforms/A1VectorLayout.h"
#include "PTO/Support/A1Target.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/ADT/MapVector.h"

using namespace mlir;
using namespace mlir::pto;

namespace {
llvm::cl::opt<bool> optimizeVectorLayout(
    "a1-optimize-vector-layout", llvm::cl::desc("Optimize compiler-owned A1 vector temporaries"),
    llvm::cl::init(false));

std::optional<int64_t> integer(Value v) {
  llvm::APInt n;
  if (!v || !matchPattern(v, m_ConstantInt(&n)) || !n.isSignedIntN(64))
    return std::nullopt;
  return n.getSExtValue();
}

struct RegionBytes {
  uint64_t begin, end;
  bool overlaps(RegionBytes b) const { return begin < b.end && b.begin < end; }
};

// An allocation may have a second SSA name at the same physical address.
// A shape, address or layout we cannot account for disables the entire plan.
struct VectorArena {
  llvm::MapVector<Value, RegionBytes> tiles;
  uint64_t end = 0;
  bool collect(func::FuncOp func) {
    for (auto type : func.getArgumentTypes())
      if (isa<TileBufType, MemRefType>(type))
        return false;
    auto result = func.walk([&](Operation *op) {
      if (isa<func::CallOp, func::CallIndirectOp, ReserveBufferOp, ImportReservedBufferOp>(op))
        return WalkResult::interrupt();
      for (Value v : op->getResults()) {
        auto tile = dyn_cast<TileBufType>(v.getType());
        if (!tile)
          continue;
        auto alloc = dyn_cast<AllocTileOp>(op);
        auto space = dyn_cast_or_null<AddressSpaceAttr>(tile.getMemorySpace());
        if (!alloc || !space || space.getAddressSpace() != AddressSpace::VEC ||
            tile.getSLayoutValueI32() || tile.getCompactModeI32() ||
            tile.getRank() != 2 || tile.getShape() != tile.getValidShape() ||
            !tile.getElementType().isIntOrFloat())
          return WalkResult::interrupt();
        auto address = integer(alloc.getAddr());
        int64_t rows = tile.getShape()[0], cols = tile.getShape()[1];
        auto bits = tile.getElementType().getIntOrFloatBitWidth();
        auto spec = getA1MemorySpec(AddressSpace::VEC);
        if (!address || *address < 0 || *address % spec.alignmentBytes ||
            uint64_t(*address) >= spec.capacityBytes || rows <= 0 || cols <= 0 ||
            uint64_t(rows) > spec.capacityBytes || uint64_t(cols) > spec.capacityBytes ||
            (bits != 16 && bits != 32))
          return WalkResult::interrupt();
        auto width = tile.getBLayoutValueI32() ? rows : cols;
        auto height = tile.getBLayoutValueI32() ? cols : rows;
        auto bytes = height * llvm::alignTo(width * (bits / 8), spec.alignmentBytes);
        uint64_t tail = *address + bytes;
        if (tail > spec.capacityBytes)
          return WalkResult::interrupt();
        tiles.insert({v, {uint64_t(*address), tail}});
        end = std::max(end, tail);
      }
      return WalkResult::advance();
    });
    return !result.wasInterrupted() && !tiles.empty();
  }

  bool overlaps(Value a, Value b) const {
    return !tiles.count(a) || !tiles.count(b) || tiles.lookup(a).overlaps(tiles.lookup(b));
  }

  // Check the interval as well as the endpoints. A different tile may
  // legally overwrite this address between two uses in explicit-address IR.
  bool stableUntil(Value v, Operation *writer, Operation *reader) const {
    if (writer->getBlock() != reader->getBlock() || !writer->isBeforeInBlock(reader))
      return false;
    for (auto *op = writer->getNextNode(); op != reader; op = op->getNextNode()) {
      auto conflict = op->walk([&](Operation *nested) {
        for (Value arg : nested->getOperands())
          if (arg != v && tiles.count(arg) && overlaps(v, arg))
            return WalkResult::interrupt();
        return WalkResult::advance();
      });
      if (conflict.wasInterrupted())
        return false;
    }
    return true;
  }

  bool privateStorage(Value v) const {
    return tiles.count(v) && llvm::none_of(tiles, [&](const auto &p) {
      return v != p.first && overlaps(v, p.first);
    });
  }
};

bool matrix(Value v) {
  auto t = dyn_cast<TileBufType>(v.getType());
  return t && t.getElementType().isF32() && !t.getBLayoutValueI32() &&
         t.getShape()[1] % 64 == 0 && t.getShape()[1] / 8 <= 255;
}

// Require a full definition before consuming bytes under another name.
// This includes implicit reinterpretations through a fresh alloc_tile.
bool defines(Operation *op, Value v) {
  if (llvm::count(op->getOperands(), v) != 1)
    return false;
  if (auto sum = dyn_cast<TRowSumOp>(op))
    return sum.getTmp() == v || sum.getDst() == v;
  if (!isa<TLoadOp, TCvtOp, TMulOp, TMulSOp, TSubOp, TColExpandMulOp, TRowExpandOp,
           TColExpandOp, TExtractOp, TExpandsOp>(op))
    return false;
  auto dps = dyn_cast<PTO_DpsInitOpInterface>(op);
  return dps && llvm::is_contained(dps.getDpsInits(), v);
}

// For every overlapping read via a different name, find a covering write
// in the same block. Never infer independence solely from SSA use counts.
bool independentAliases(const VectorArena &arena, Value v) {
  if (!arena.tiles.count(v))
    return false;
  auto bytes = arena.tiles.lookup(v);
  for (auto [other, extent] : arena.tiles) {
    if (other == v || !bytes.overlaps(extent))
      continue;
    for (auto *user : other.getUsers()) {
      if (defines(user, other))
        continue;
      bool killed = false;
      for (Operation *op = user->getPrevNode(); op && !killed; op = op->getPrevNode()) {
        if (llvm::is_contained(op->getOperands(), v))
          break;
        for (Value val : op->getOperands()) {
          if (!arena.tiles.count(val) || !defines(op, val))
            continue;
          auto write = arena.tiles.lookup(val);
          if (write.begin <= std::max(bytes.begin, extent.begin) &&
              write.end >= std::min(bytes.end, extent.end))
            killed = true;
        }
      }
      if (!killed)
        return false;
    }
  }
  return true;
}

bool canIsolate(Value v, const VectorArena &arena) {
  if (!llvm::hasNItems(v.getUses(), 2) || arena.privateStorage(v))
    return false;
  TCvtOp convert;
  TStoreOp store;
  for (auto *user : v.getUsers()) {
    if (auto cvt = dyn_cast<TCvtOp>(user))
      convert = cvt;
    if (auto write = dyn_cast<TStoreOp>(user))
      store = write;
  }
  if (!convert || !store || convert.getDst() != v || store.getSrc() != v ||
      !defines(convert, v) || convert.getTmp() ||
      convert->getBlock() != store->getBlock() || !convert->isBeforeInBlock(store) ||
      !convert->getParentOfType<scf::ForOp>() || arena.overlaps(v, convert.getSrc()))
    return false;
  return arena.stableUntil(v, convert, store) && independentAliases(arena, v);
}

void relocate(Value v, uint64_t offset) {
  auto alloc = v.getDefiningOp<AllocTileOp>();
  OpBuilder builder(alloc);
  auto value = builder.create<arith::ConstantOp>(alloc.getLoc(),
      builder.getIntegerAttr(alloc.getAddr().getType(), offset));
  alloc.getAddrMutable().assign(value.getResult());
}

class A1VectorLayoutPass final
    : public PassWrapper<A1VectorLayoutPass, OperationPass<func::FuncOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(A1VectorLayoutPass)
  StringRef getArgument() const final { return "pto-a1-vector-layout"; }
  void runOnOperation() override {
    auto func = getOperation();
    VectorArena arena;
    if (!optimizeVectorLayout || !arena.collect(func))
      return;
    constexpr uint64_t period = 512;
    uint64_t cursor = llvm::alignTo(arena.end, period);
    llvm::MapVector<Value, uint64_t> plan;
    for (auto [tile, range] : arena.tiles) {
      if (!canIsolate(tile, arena))
        continue;
      uint64_t next = cursor + llvm::alignTo(range.end - range.begin, period);
      if (next <= kA1UBCapacityBytes) {
        plan[tile] = cursor;
        cursor = next;
      }
    }

    // A repeated matrix read and its broadcast row can contend for the same
    // UB bank phase. Translate a closed suffix, preserving all internal aliases.
    uint64_t boundary = kA1UBCapacityBytes;
    func.walk([&](TMulSOp mul) {
      auto dst = mul.getDst();
      if (!arena.tiles.count(dst) || !arena.tiles.count(mul.getSrc0()) || !matrix(dst) ||
          !mul->getParentOfType<scf::ForOp>())
        return;
      auto start = arena.tiles.lookup(dst).begin;
      if (start != arena.tiles.lookup(mul.getSrc0()).begin || !start ||
          start % period || (cast<TileBufType>(dst.getType()).getShape()[1] * sizeof(float)) % period)
        return;
      for (auto *user : dst.getUsers()) {
        auto product = dyn_cast<TColExpandMulOp>(user);
        if (!product || product.getSrc0() != dst)
          continue;
        auto row = product.getSrc1();
        for (auto *producer : row.getUsers()) {
          auto extract = dyn_cast<TExtractOp>(producer);
          if (extract && extract.getDst() == row && arena.tiles.count(extract.getSrc())) {
            auto source = arena.tiles.lookup(extract.getSrc());
            if (source.end <= start && source.begin % period == start % period)
              boundary = std::min(boundary, start);
          }
        }
      }
    });
    const uint64_t shift = period / 2;
    const uint64_t padding = llvm::alignTo(arena.end + shift, period) - llvm::alignTo(arena.end, period);
    if (boundary < kA1UBCapacityBytes && cursor + padding <= kA1UBCapacityBytes &&
        llvm::none_of(arena.tiles, [&](const auto &pair) {
          return pair.second.begin < boundary && boundary < pair.second.end;
        })) {
      for (auto &item : plan)
        item.second += padding;
      for (auto [tile, range] : arena.tiles)
        if (range.begin >= boundary && !plan.count(tile))
          plan[tile] = range.begin + shift;
    }
    for (auto [tile, offset] : plan)
      relocate(tile, offset);
  }
};
} // namespace

std::unique_ptr<Pass> mlir::pto::createA1VectorLayoutPass() {
  return std::make_unique<A1VectorLayoutPass>();
}

namespace {
struct Call {
  StringRef name;
  SmallVector<Value, 4> inputs;
};
using Plan = DenseMap<Operation *, Call>;

bool inBounds(Value index, int64_t rows) {
  if (auto constant = integer(index))
    return *constant >= 0 && *constant < rows;
  auto arg = dyn_cast<BlockArgument>(index);
  if (!arg)
    return false;
  auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
  if (!loop || loop.getInductionVar() != index)
    return false;
  auto lo = integer(loop.getLowerBound()), hi = integer(loop.getUpperBound());
  auto step = integer(loop.getStep());
  return lo && hi && step && *lo >= 0 && *hi <= rows && *step > 0;
}

bool rowView(TExtractOp op, const VectorArena &arena) {
  auto src = op.getSrc(), dst = op.getDst();
  if (!matrix(src) || !matrix(dst) || op->getNumOperands() != 4 ||
      op.getReluPreMode() != ReluPreMode::NoRelu || op.getAccToVecModeAttr() ||
      op->getNumResults() || integer(op.getIndexCol()) != 0 ||
      !arena.privateStorage(src) || !independentAliases(arena, dst))
    return false;
  auto from = cast<TileBufType>(src.getType()).getShape();
  auto to = cast<TileBufType>(dst.getType()).getShape();
  if (to[0] != 1 || to[1] != from[1] || !inBounds(op.getIndexRow(), from[0]))
    return false;
  for (auto &use : dst.getUses()) {
    auto *user = use.getOwner();
    if (user == op)
      continue;
    if (!arena.stableUntil(dst, op, user))
      return false;
    if (auto expand = dyn_cast<TColExpandOp>(user)) {
      if (expand.getSrc() != dst || expand.getDst() == dst)
        return false;
    } else if (auto mul = dyn_cast<TColExpandMulOp>(user)) {
      if (mul.getSrc1() != dst || mul.getDst() == dst)
        return false;
    } else {
      return false;
    }
  }
  // Extending the source lifetime across a write would observe the new row.
  for (auto *user : src.getUsers()) {
    if (auto extract = dyn_cast<TExtractOp>(user))
      if (extract.getSrc() == src && extract.getDst() != src)
        continue;
    Operation *scope = op;
    while (scope && scope->getBlock() != user->getBlock())
      scope = scope->getParentOp();
    if (!scope || !user->isBeforeInBlock(scope) || !defines(user, src))
      return false;
  }
  return true;
}

bool onlyWriterAndUser(Value tile, Operation *writer, Operation *reader) {
  return llvm::hasNItems(tile.getUses(), 2) &&
         llvm::all_of(tile.getUsers(), [&](Operation *op) { return op == writer || op == reader; });
}

bool planOuter(TMulAccOp acc, Value row, const VectorArena &arena, Plan &pending) {
  auto *previous = acc->getPrevNode();
  while (previous && isa<BarrierOp>(previous))
    previous = previous->getPrevNode();
  auto expand = dyn_cast_or_null<TRowExpandOp>(previous);
  if (!expand || expand->getNumResults() || expand.getDst() != acc.getRhs() ||
      !onlyWriterAndUser(expand.getDst(), expand, acc) ||
      !independentAliases(arena, expand.getDst()))
    return false;
  Value column = expand.getSrc(), scratch = expand.getDst(), dst = acc.getDst();
  auto t = cast<TileBufType>(column.getType());
  auto shape = cast<TileBufType>(dst.getType()).getShape();
  if (!t.getElementType().isF32() || t.getBLayoutValueI32() != 1 ||
      t.getShape()[0] != shape[0] || t.getShape()[1] != 1 ||
      shape[0] % 8 || shape[0] > 255 || dst.getType() != scratch.getType() ||
      dst.getType() != acc.getLhs().getType() || arena.overlaps(dst, scratch) ||
      arena.overlaps(dst, column) || arena.overlaps(scratch, column))
    return false;
  pending[expand] = {};
  pending[acc] = {"PTOAS__A1_OUTER_ACC", {dst, row, column, scratch}};
  return true;
}

void planBroadcast(TColExpandOp op, const VectorArena &arena, Plan &plan) {
  auto row = op.getSrc(), dense = op.getDst();
  if (op->getNumResults() || !matrix(row) || !matrix(dense) || !independentAliases(arena, dense))
    return;
  auto from = cast<TileBufType>(row.getType()).getShape();
  auto to = cast<TileBufType>(dense.getType()).getShape();
  if (from[0] != 1 || from[1] != to[1])
    return;
  // Only extend rows with immutable backing storage. A view may reuse a
  // temporary address immediately after the original expansion.
  bool stable = arena.privateStorage(row);
  for (auto *user : row.getUsers()) {
    if (user == op)
      continue;
    if (auto extract = dyn_cast<TExtractOp>(user)) {
      if (extract.getDst() == row && plan.count(extract)) {
        stable = true;
        continue;
      }
    }
    if (!defines(user, row) || user->getBlock() != op->getBlock() ||
        !user->isBeforeInBlock(op))
      return;
  }
  if (!stable)
    return;
  Plan pending;
  for (auto *user : dense.getUsers()) {
    if (user == op)
      continue;
    if (!arena.stableUntil(dense, op, user) || user->getNumResults())
      return;
    if (auto mul = dyn_cast<TMulOp>(user)) {
      if (mul.getSrc1() != dense || mul.getSrc0() == dense ||
          mul.getDst().getType() != dense.getType() || mul.getSrc0().getType() != dense.getType() ||
          arena.overlaps(mul.getDst(), mul.getSrc0()))
        return;
      pending[mul] = {"TCOLEXPANDMUL", {mul.getDst(), mul.getSrc0(), row}};
    } else if (auto acc = dyn_cast<TMulAccOp>(user)) {
      if (acc.getLhs() != dense || !planOuter(acc, row, arena, pending))
        return;
    } else {
      return;
    }
  }
  if (!pending.empty()) {
    plan[op] = {};
    plan.insert(pending.begin(), pending.end());
  }
}

// Do not consume user-supplied attributes or match printed C++. The analysis
// and the replacement share identity only during this dialect conversion.
struct VectorCall final : ConversionPattern {
  Plan plan;
  VectorCall(TypeConverter &tc, MLIRContext *ctx, Plan plan)
      : ConversionPattern(tc, MatchAnyOpTypeTag(), 20, ctx), plan(std::move(plan)) {}
  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value>,
                                ConversionPatternRewriter &rewriter) const override {
    auto found = plan.find(op);
    if (found == plan.end())
      return failure();
    const auto &call = found->second;
    if (!call.name.empty()) {
      SmallVector<Value> args;
      if (failed(rewriter.getRemappedValues(call.inputs, args)))
        return failure();
      rewriter.create<emitc::CallOpaqueOp>(op->getLoc(), TypeRange{}, call.name,
                                          ArrayAttr{}, ArrayAttr{}, args);
    }
    rewriter.eraseOp(op);
    return success();
  }
};

constexpr const char *rowHelper = R"cpp(
template <typename Dst, typename Src, typename Index>
static AICORE inline void PTOAS__A1_ROW_VIEW(Dst &dst, Src &src, Index index) {
  TASSIGN(dst, reinterpret_cast<uintptr_t>(src.data() + index * Src::Cols));
}
)cpp";

constexpr const char *outerHelper = R"cpp(
template <typename Matrix, typename Row, typename Column>
static AICORE inline void PTOAS__A1_OUTER_ACC(Matrix &dst, Row &row, Column &column,
                                             Matrix &scratch) {
  constexpr unsigned rows = Matrix::Rows;
  constexpr unsigned cols = Matrix::Cols;
  static_assert(rows % 8 == 0 && rows <= 255 && cols % 64 == 0 && cols / 8 <= 255);
  static_assert(Matrix::Numel >= 2 * rows * 8);
  // Copy the factor bits into eight lanes per row. No FP conversion.
  auto *packed = reinterpret_cast<__ubuf__ int32_t *>(scratch.data());
  auto *tmp = packed + rows * 8;
  auto *factors = reinterpret_cast<__ubuf__ int32_t *>(column.data());
  set_mask_norm();
  set_vector_mask(0, UINT64_MAX);
  vadds(tmp, factors, int32_t{0}, rows / 8, 1, 0, 8, 1);
  pipe_barrier(PIPE_V);
  for (unsigned group = 0; group < rows / 8; ++group) {
    v4dtrans(reinterpret_cast<__ubuf__ uint32_t *>(packed + group * 64),
             reinterpret_cast<__ubuf__ uint32_t *>(tmp + group * 64), 8, 8, true);
  }
  pipe_barrier(PIPE_V);
  auto *coefficients = reinterpret_cast<__ubuf__ float *>(packed);
  for (unsigned col = 0; col < cols; col += 64)
    vmla(dst.data() + col, row.data() + col, coefficients, rows, 1, 1, 0, cols / 8, 0, 1);
  pipe_barrier(PIPE_V);
  set_vector_mask(UINT64_MAX, UINT64_MAX);
}
)cpp";
} // namespace

void mlir::pto::addA1VectorPatterns(RewritePatternSet &patterns, TypeConverter &tc,
                                     ModuleOp module) {
  if (!optimizeVectorLayout)
    return;
  Plan plan;
  module.walk([&](func::FuncOp func) {
    VectorArena arena;
    if (!arena.collect(func))
      return;
    func.walk([&](TExtractOp op) {
      if (rowView(op, arena))
        plan[op] = {"PTOAS__A1_ROW_VIEW", {op.getDst(), op.getSrc(), op.getIndexRow()}};
    });
    func.walk([&](TColExpandOp op) { planBroadcast(op, arena, plan); });
  });
  if (plan.empty() || module.getOps<func::FuncOp>().empty())
    return;
  // The generated header defines AICORE, PTO tile types and intrinsics.
  // Emit these helpers after the preamble but before the first kernel.
  OpBuilder builder(*module.getOps<func::FuncOp>().begin());
  auto emit = [&](StringRef name, StringRef code) {
    if (llvm::any_of(plan, [&](const auto &p) { return p.second.name == name; }))
      builder.create<emitc::VerbatimOp>(module.getLoc(), builder.getStringAttr(code));
  };
  emit("PTOAS__A1_ROW_VIEW", rowHelper);
  emit("PTOAS__A1_OUTER_ACC", outerHelper);
  patterns.add<VectorCall>(tc, module.getContext(), std::move(plan));
}
