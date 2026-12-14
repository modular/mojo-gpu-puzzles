# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

from max.gpu import thread_idx, block_idx, block_dim
from max.gpu.sync import barrier
from max.gpu.host import DeviceContext, HostBuffer, DeviceBuffer
from layout import TileTensor, Coord
from layout.tensor_engine import TensorEngine
from layout.layout import row_major, TensorLayout
from layout.tile_tensor import stack_allocation
from std.math import ceildiv, exp
from std.bit import log2_ceil
from std.utils.numerics import max_finite, min_finite
import extensibility

from extensibility import Input, Output, Tensor, TileTensorable

comptime SEQ_LEN = 16  # This must be equal to SEQ_LEN in p19.py
comptime D = 16  # This must be equal to D in p19.py

comptime TRANSPOSE_BLOCK_DIM_XY = 16  # Square blocks for input and output
comptime MATMUL_BLOCK_DIM_XY = 16  # Square blocks for a, b and output
comptime MATMUL_NUM_THREADS = MATMUL_BLOCK_DIM_XY * MATMUL_BLOCK_DIM_XY
comptime MATMUL_BLOCK_DIM_COUNT = 2
comptime SOFTMAX_BLOCK_DIM_X = 1 << log2_ceil(SEQ_LEN)


# Tiled matrix multiplication (from p16), updated to:
# 1) Support different layouts for input (a, b) and output TileTensors.
# 2) Handle cases where the inner dimension is not a multiple of MATMUL_BLOCK_DIM_XY.
# 3) Explicitly check for out-of-bounds elements.
# The approach still tiles all three TileTensors (a, b, and output) into identical square tiles
# of size (MATMUL_BLOCK_DIM_XY x MATMUL_BLOCK_DIM_XY) with each thread loading one element
# from a and b, and writing one element to output.
def matmul_idiomatic_tiled[
    rows: Int,
    cols: Int,
    inner: Int,
    OutLayout: TensorLayout,
    ALayout: TensorLayout,
    BLayout: TensorLayout,
    Engine: TensorEngine,
    dtype: DType = .float32,
](
    output: TileTensor[mut=True, dtype, OutLayout, MutAnyOrigin, Engine=Engine],
    a: TileTensor[mut=False, dtype, ALayout, ImmAnyOrigin, Engine=Engine],
    b: TileTensor[mut=False, dtype, BLayout, ImmAnyOrigin, Engine=Engine],
) where (Engine.element_size == 1):
    """Updated idiomatic tiled matrix multiplication from p16."""
    var local_row = thread_idx.y
    var local_col = thread_idx.x
    var tiled_row = block_idx.y * MATMUL_BLOCK_DIM_XY + local_row
    var tiled_col = block_idx.x * MATMUL_BLOCK_DIM_XY + local_col

    # Get the tile of the output matrix that this thread block is responsible for
    var out_tile = output.tile[MATMUL_BLOCK_DIM_XY, MATMUL_BLOCK_DIM_XY](
        block_idx.y, block_idx.x
    )
    comptime shared_layout = row_major[
        MATMUL_BLOCK_DIM_XY, MATMUL_BLOCK_DIM_XY
    ]()
    var a_shared = stack_allocation[dtype=dtype, address_space=.shared](
        shared_layout
    )
    var b_shared = stack_allocation[dtype=dtype, address_space=.shared](
        shared_layout
    )
    var acc: output.ElementType = 0

    comptime for idx in range(ceildiv(inner, MATMUL_BLOCK_DIM_XY)):
        # Get tiles from A and B matrices
        var a_tile_row_start = block_idx.y * MATMUL_BLOCK_DIM_XY
        var a_tile_col_start = idx * MATMUL_BLOCK_DIM_XY
        var b_tile_row_start = idx * MATMUL_BLOCK_DIM_XY
        var b_tile_col_start = block_idx.x * MATMUL_BLOCK_DIM_XY

        # Synchronously load tiles to shared memory - each thread loads one element
        var a_global_row = a_tile_row_start + local_row
        var a_global_col = a_tile_col_start + local_col
        if a_global_row < rows and a_global_col < inner:
            a_shared[local_row, local_col] = rebind[Scalar[dtype]](
                a[a_global_row, a_global_col]
            )
        else:
            a_shared[local_row, local_col] = 0

        var b_global_row = b_tile_row_start + local_row
        var b_global_col = b_tile_col_start + local_col
        if b_global_row < inner and b_global_col < cols:
            b_shared[local_row, local_col] = rebind[Scalar[dtype]](
                b[b_global_row, b_global_col]
            )
        else:
            b_shared[local_row, local_col] = 0

        barrier()

        # Compute partial matrix multiplication for this tile
        comptime k_max = min(
            MATMUL_BLOCK_DIM_XY, inner - idx * MATMUL_BLOCK_DIM_XY
        )
        comptime for k in range(k_max):
            if tiled_row < rows and tiled_col < cols:
                acc += rebind[Scalar[dtype]](a_shared[local_row, k]) * rebind[
                    Scalar[dtype]
                ](b_shared[k, local_col])

        barrier()

    # Write final result with bounds checking (needed for attention's variable sizes)
    if tiled_row < rows and tiled_col < cols:
        out_tile[Coord(local_row, local_col)] = rebind[Scalar[dtype]](acc)


# ANCHOR: transpose_kernel_solution
def transpose_kernel[
    rows: Int,
    cols: Int,
    OutLayout: TensorLayout,
    InLayout: TensorLayout,
    Engine: TensorEngine,
    dtype: DType = .float32,
](
    output: TileTensor[mut=True, dtype, OutLayout, MutAnyOrigin, Engine=Engine],
    inp: TileTensor[mut=False, dtype, InLayout, ImmAnyOrigin, Engine=Engine],
) where (Engine.element_size == 1):
    """Transposes matrix using shared memory tiling for coalesced access."""
    comptime assert output.flat_rank == 2

    comptime shared_layout = row_major[
        TRANSPOSE_BLOCK_DIM_XY, TRANSPOSE_BLOCK_DIM_XY
    ]()
    var shared_tile = stack_allocation[dtype=dtype, address_space=.shared](
        shared_layout
    )

    var local_row = thread_idx.y
    var local_col = thread_idx.x

    var global_row = block_idx.y * TRANSPOSE_BLOCK_DIM_XY + local_row
    var global_col = block_idx.x * TRANSPOSE_BLOCK_DIM_XY + local_col

    if global_row < rows and global_col < cols:
        shared_tile[local_row, local_col] = rebind[Scalar[dtype]](
            inp[global_row, global_col]
        )

    barrier()

    var out_row = block_idx.x * TRANSPOSE_BLOCK_DIM_XY + local_row
    var out_col = block_idx.y * TRANSPOSE_BLOCK_DIM_XY + local_col

    # Store data from shared memory to global memory (coalesced write)
    # Note: we transpose the shared memory access pattern
    if out_row < cols and out_col < rows:
        output[out_row, out_col] = shared_tile[local_col, local_row]


# ANCHOR_END: transpose_kernel_solution


# Apply softmax to attention scores taken from p18
def softmax_gpu_kernel[
    input_size: Int,
    LayoutType: TensorLayout,
    Engine: TensorEngine,
    dtype: DType = .float32,
](
    output: TileTensor[
        mut=True, dtype, LayoutType, MutAnyOrigin, Engine=Engine
    ],
    input: TileTensor[
        mut=False, dtype, LayoutType, ImmAnyOrigin, Engine=Engine
    ],
) where (Engine.element_size == 1):
    comptime assert (
        dtype.is_floating_point()
    ), "dtype must be a floating-point type"
    comptime softmax_layout = row_major[SOFTMAX_BLOCK_DIM_X]()
    var shared_max = stack_allocation[dtype=dtype, address_space=.shared](
        softmax_layout
    )
    var shared_sum = stack_allocation[dtype=dtype, address_space=.shared](
        softmax_layout
    )
    var global_i = thread_idx.x

    # Initialize out-of-bounds (shared_max[local_i], global_i >= input_size) shared memory addresses to the minimum
    # finite value for dtype, ensuring that if these elements are accessed in the parallel max reduction below they
    # do not influence the result (max(min_finite, x) == x for any x).
    var val: Scalar[dtype] = min_finite[dtype]()
    if global_i < input_size:
        val = rebind[Scalar[dtype]](input[global_i])
    shared_max[global_i] = val

    barrier()

    # Parallel reduction to find max similar to reduction we saw before
    var stride = SOFTMAX_BLOCK_DIM_X // 2
    while stride > 0:
        if global_i < stride:
            shared_max[global_i] = max(
                shared_max[global_i], shared_max[global_i + stride]
            )
        barrier()
        stride = stride // 2

    var block_max = shared_max[0]

    # Initialize out-of-bounds (shared_max[global_i], global_i >= input_size) shared memory addresses to 0.0,
    # ensuring that if these elements are accessed in the parallel sum reduction below they
    # do not influence the result (adding 0.0 does not change the sum).
    var exp_val: Scalar[dtype] = 0.0
    if global_i < input_size:
        exp_val = rebind[Scalar[dtype]](exp(val - block_max))
    shared_sum[global_i] = exp_val
    barrier()

    # Parallel reduction for sum similar to reduction we saw before
    stride = SOFTMAX_BLOCK_DIM_X // 2
    while stride > 0:
        if global_i < stride:
            shared_sum[global_i] += shared_sum[global_i + stride]
        barrier()
        stride = stride // 2

    var block_sum = shared_sum[0]

    # Normalize by sum
    if global_i < input_size:
        output[Coord(global_i)] = exp_val / block_sum


# CPU implementation for vector attention
def attention_cpu_kernel[
    seq_len: Int,
    d: Int,
    OutLayout: TensorLayout,
    QLayout: TensorLayout,
    KLayout: TensorLayout,
    VLayout: TensorLayout,
    Engine: TensorEngine,
    dtype: DType = .float32,
](
    output: TileTensor[mut=True, dtype, OutLayout, MutAnyOrigin, Engine=Engine],
    q: TileTensor[mut=False, dtype, QLayout, ImmAnyOrigin, Engine=Engine],
    k: TileTensor[mut=False, dtype, KLayout, ImmAnyOrigin, Engine=Engine],
    v: TileTensor[mut=False, dtype, VLayout, ImmAnyOrigin, Engine=Engine],
) where (Engine.element_size == 1):
    """CPU implementation of vector attention."""
    comptime assert output.flat_rank == 1

    var scores = List[Float32]()
    var weights = List[Float32]()
    for _ in range(seq_len):
        scores.append(0.0)
        weights.append(0.0)

    # Compute attention scores: Q · K[i] for each row i of K
    for i in range(seq_len):
        var score: Float32 = 0.0
        for dim in range(d):
            score = score + rebind[Float32](q[dim]) * rebind[Float32](k[i, dim])
        scores[i] = score

    var max_score: Float32 = scores[0]
    for i in range(1, seq_len):
        if scores[i] > max_score:
            max_score = scores[i]

    var sum_exp: Float32 = 0.0
    for i in range(seq_len):
        weights[i] = exp(scores[i] - max_score)
        sum_exp = sum_exp + weights[i]

    for i in range(seq_len):
        weights[i] = weights[i] / sum_exp

    for dim in range(d):
        var weighted_sum: Float32 = 0.0
        for i in range(seq_len):
            weighted_sum = weighted_sum + weights[i] * rebind[Float32](
                v[i, dim]
            )
        output[dim] = rebind[Scalar[dtype]](weighted_sum)


@extensibility.register("attention")
struct AttentionCustomOp:
    @staticmethod
    def execute[
        seq_len: Int,
        d: Int,
        dtype: DType = .float32,
    ](
        output: Some[Output & Tensor],  # Output vector (d,)
        q: Some[Input & Tensor],  # Query vector (d,)
        k: Some[Input & Tensor],  # Key matrix (seq_len, d)
        v: Some[Input & Tensor],  # Value matrix (seq_len, d)
        ctx: DeviceContext,
    ) raises:
        # Define layouts
        comptime layout_scores = row_major[seq_len]()

        # Dense arguments can be viewed as TileTensors over their storage.
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(v), TileTensorable)
        comptime assert type_of(output).rank == 1, "output must be a 1D tensor"
        comptime assert type_of(q).rank == 1, "q must be a 1D tensor"
        comptime assert type_of(k).rank == 2, "k must be a 2D tensor"
        comptime assert type_of(v).rank == 2, "v must be a 2D tensor"
        var output_tensor = TileTensor(
            ptr=output.to_tile_tensor[dtype]().unsafe_ptr(),
            layout=row_major[d](),
        ).as_unsafe_any_origin()
        var q_tensor = TileTensor(
            ptr=q.to_tile_tensor[dtype]().as_imm().unsafe_ptr(),
            layout=row_major[d](),
        ).as_unsafe_any_origin()
        var k_tensor = TileTensor(
            ptr=k.to_tile_tensor[dtype]().as_imm().unsafe_ptr(),
            layout=row_major[seq_len, d](),
        ).as_unsafe_any_origin()
        var v_tensor = TileTensor(
            ptr=v.to_tile_tensor[dtype]().as_imm().unsafe_ptr(),
            layout=row_major[seq_len, d](),
        ).as_unsafe_any_origin()
        comptime if ctx.target.is_gpu():
            # Define layouts for matrix multiplication
            # Q reshaped to (1, d)
            comptime layout_q_2d = row_major[1, d]()
            comptime Q2DLayout = type_of(layout_q_2d)
            # K^T is (d, seq_len)
            comptime layout_k_t = row_major[d, seq_len]()
            comptime KTLayout = type_of(layout_k_t)
            # Scores as (1, seq_len)
            comptime layout_scores_2d = row_major[1, seq_len]()
            comptime Scores2DLayout = type_of(layout_scores_2d)
            # Weights as (1, seq_len)
            comptime layout_weights_2d = row_major[1, seq_len]()
            comptime Weights2DLayout = type_of(layout_weights_2d)
            # Result as (1, d)
            comptime layout_result_2d = row_major[1, d]()
            comptime Result2DLayout = type_of(layout_result_2d)

            # Transpose implementation limited to square (TRANSPOSE_BLOCK_DIM_XY x TRANSPOSE_BLOCK_DIM_XY) thread blocks
            comptime transpose_threads_per_block = (
                TRANSPOSE_BLOCK_DIM_XY,
                TRANSPOSE_BLOCK_DIM_XY,
            )
            # Tile over the K (seq_len, d) matrix
            comptime transpose_blocks_per_grid = (
                ceildiv(d, TRANSPOSE_BLOCK_DIM_XY),
                ceildiv(seq_len, TRANSPOSE_BLOCK_DIM_XY),
            )
            # Matmul implementation limited to square (MATMUL_BLOCK_DIM_XY x MATMUL_BLOCK_DIM_XY) thread blocks
            comptime matmul_threads_per_block = (
                MATMUL_BLOCK_DIM_XY,
                MATMUL_BLOCK_DIM_XY,
            )
            # seq_len outputs ( Q @ K^T = (1, d) @ (d, seq_len) -> (1, seq_len) ) with one thread per output
            comptime scores_blocks_per_grid = (
                seq_len + MATMUL_BLOCK_DIM_XY - 1
            ) // MATMUL_BLOCK_DIM_XY
            comptime softmax_threads = SOFTMAX_BLOCK_DIM_X
            comptime softmax_blocks_per_grid = 1
            # d outputs ( weights @ V = (1, seq_len) @ (seq_len, d) -> (1, d) ) with one thread per output
            comptime result_blocks_per_grid = (
                d + MATMUL_BLOCK_DIM_XY - 1
            ) // MATMUL_BLOCK_DIM_XY

            # Allocate minimal temporary buffers - reuse same buffer for different shapes
            var k_t_buf = ctx.enqueue_create_buffer[dtype](
                seq_len * d
            )  # K^T as (d, seq_len)
            var scores_weights_buf = ctx.enqueue_create_buffer[dtype](
                seq_len
            )  # Reused for scores and weights

            var k_t = TileTensor(k_t_buf, layout_k_t)

            # ANCHOR: attention_orchestration_solution

            # Step 1: Reshape Q from (d,) to (1, d) - no buffer needed
            var q_2d = q_tensor.reshape(layout_q_2d)

            # Step 2: Transpose K from (seq_len, d) to K^T (d, seq_len)\
            comptime kernel = transpose_kernel[
                seq_len, d, KTLayout, k_tensor.LayoutType, k_t.Engine, dtype
            ]

            ctx.enqueue_function[kernel](
                k_t,
                k_tensor,
                grid_dim=transpose_blocks_per_grid,
                block_dim=transpose_threads_per_block,
            )

            # Step 3: Compute attention scores using matmul: Q @ K^T = (1, d) @ (d, seq_len) -> (1, seq_len)
            # This computes Q · K^T[i] = Q · K[i] for each column i of K^T (which is row i of K)
            # Reuse scores_weights_buf as (1, seq_len) for scores
            # The kernel's inputs are read-only: pass mutable views such as k_t as k_t.as_imm()
            var scores_2d = TileTensor(scores_weights_buf, layout_scores_2d)
            comptime kernel2 = matmul_idiomatic_tiled[
                1,
                seq_len,
                d,
                Scores2DLayout,
                Q2DLayout,
                KTLayout,
                scores_2d.Engine,
                dtype,
            ]

            ctx.enqueue_function[kernel2](
                scores_2d,
                q_2d,
                k_t.as_imm(),
                grid_dim=scores_blocks_per_grid,
                block_dim=matmul_threads_per_block,
            )

            # Step 4: Reshape scores from (1, seq_len) to (seq_len,) for softmax
            var weights = scores_2d.reshape(layout_scores)

            # Step 5: Apply softmax to get attention weights (in-place)
            comptime ScoresLayout = type_of(layout_scores)
            # Create two TileTensor views from the underlying buffer to avoid aliasing error
            var weights_out = TileTensor(scores_weights_buf, layout_scores)
            var weights_in_tt = TileTensor(scores_weights_buf, layout_scores)
            var weights_in = rebind[
                TileTensor[
                    mut=False,
                    dtype,
                    ScoresLayout,
                    ImmAnyOrigin,
                    Engine=weights_in_tt.Engine,
                ]
            ](weights_in_tt)
            comptime kernel3 = softmax_gpu_kernel[
                seq_len, ScoresLayout, weights_out.Engine, dtype
            ]
            ctx.enqueue_function[kernel3](
                weights_out,
                weights_in,
                grid_dim=softmax_blocks_per_grid,
                block_dim=softmax_threads,
            )
            # Step 6: Reshape weights from (seq_len,) to (1, seq_len) for final matmul
            var weights_2d = weights.reshape(layout_weights_2d)

            # Step 7: Compute final result using matmul: weights @ V = (1, seq_len) @ (seq_len, d) -> (1, d)
            # Reuse out_tensor reshaped as (1, d) for result
            # As in step 3, pass mutable views such as weights_2d with .as_imm()
            var result_2d = output_tensor.reshape(layout_result_2d)
            comptime kernel4 = matmul_idiomatic_tiled[
                1,
                d,
                seq_len,
                Result2DLayout,
                Weights2DLayout,
                v_tensor.LayoutType,
                result_2d.Engine,
                dtype,
            ]

            ctx.enqueue_function[kernel4](
                result_2d,
                weights_2d.as_imm(),
                v_tensor,
                grid_dim=result_blocks_per_grid,
                block_dim=matmul_threads_per_block,
            )

            # ANCHOR_END: attention_orchestration_solution

        elif ctx.target.is_cpu():
            attention_cpu_kernel[
                seq_len,
                d,
                output_tensor.LayoutType,
                q_tensor.LayoutType,
                k_tensor.LayoutType,
                v_tensor.LayoutType,
                output_tensor.Engine,
                dtype,
            ](output_tensor, q_tensor, k_tensor, v_tensor)

        else:
            raise Error("Unsupported target: " + ctx.target.device_kind_label())
