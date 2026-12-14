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
from std.math import ceildiv, sqrt
from max.gpu import thread_idx, block_idx, block_dim
from max.gpu.sync import barrier
from std.atomic import Atomic
from layout import TileTensor, Coord
from layout.tensor_engine import TensorEngine
from layout.layout import row_major, TensorLayout
from layout.tile_tensor import stack_allocation
import extensibility

from max.gpu.host import DeviceContext

from extensibility import Input, Output, Tensor, TileTensorable
from std.utils import StaticTuple

comptime MATMUL_BLOCK_DIM_XY = 16  # Square blocks for a, b and output
comptime MATMUL_NUM_THREADS = MATMUL_BLOCK_DIM_XY * MATMUL_BLOCK_DIM_XY
comptime MATMUL_BLOCK_DIM_COUNT = 2
comptime TRANSPOSE_BLOCK_DIM_XY = 16  # Square blocks for input and output


# ANCHOR: matmul_idiomatic_tiled
# Idiomatic tiled matmul from p19.mojo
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
    """Idiomatic tiled matrix multiplication from p19."""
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
        # Synchronously load tiles to shared memory - each thread loads one element
        var a_tile_row_start = block_idx.y * MATMUL_BLOCK_DIM_XY
        var a_tile_col_start = idx * MATMUL_BLOCK_DIM_XY
        var b_tile_row_start = idx * MATMUL_BLOCK_DIM_XY
        var b_tile_col_start = block_idx.x * MATMUL_BLOCK_DIM_XY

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

    # Write final result with bounds checking (needed for variable matrix sizes)
    if tiled_row < rows and tiled_col < cols:
        out_tile[Coord(local_row, local_col)] = rebind[Scalar[dtype]](acc)


# ANCHOR_END: matmul_idiomatic_tiled


# ANCHOR: layernorm_kernel_solution
def layernorm_kernel[
    batch_size: Int,
    seq_len: Int,
    hidden_dim: Int,
    OutputLayout: TensorLayout,
    InputLayout: TensorLayout,
    LnParamsLayout: TensorLayout,
    Engine: TensorEngine,
    dtype: DType = .float32,
](
    output: TileTensor[
        mut=True, dtype, OutputLayout, MutAnyOrigin, Engine=Engine
    ],
    input: TileTensor[
        mut=False, dtype, InputLayout, ImmAnyOrigin, Engine=Engine
    ],
    ln_weight: TileTensor[
        mut=False, dtype, LnParamsLayout, ImmAnyOrigin, Engine=Engine
    ],
    ln_bias: TileTensor[
        mut=False, dtype, LnParamsLayout, ImmAnyOrigin, Engine=Engine
    ],
) where (Engine.element_size == 1):
    var batch_idx = block_idx.x
    var seq_idx = block_idx.y
    var hidden_idx = thread_idx.x

    if (
        batch_idx >= batch_size
        or seq_idx >= seq_len
        or hidden_idx >= hidden_dim
    ):
        return

    # Compute statistics for this sequence position (redundant but simple)
    var sum_val: Scalar[dtype] = 0
    var sq_sum: Scalar[dtype] = 0

    comptime for h in range(hidden_dim):
        var val = input[batch_idx, seq_idx, h]
        sum_val += rebind[Scalar[dtype]](val)
        sq_sum += rebind[Scalar[dtype]](val * val)

    var mean_val = sum_val / Scalar[dtype](hidden_dim)
    var var_val = (sq_sum / Scalar[dtype](hidden_dim)) - (mean_val * mean_val)
    var inv_std = 1.0 / sqrt(var_val + 1e-5)

    # Apply LayerNorm to this element
    var input_val = input[batch_idx, seq_idx, hidden_idx]
    var normalized = (input_val - mean_val) * inv_std * rebind[Scalar[dtype]](
        ln_weight[hidden_idx]
    ) + rebind[Scalar[dtype]](ln_bias[hidden_idx])
    output[Coord(batch_idx, seq_idx, hidden_idx)] = normalized


# ANCHOR_END: layernorm_kernel_solution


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
    """Transposes matrix using shared memory tiling for coalesced access.
    We will learn more about coalesced access in the next part.
    """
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


# ANCHOR: add_bias_kernel
def add_bias_kernel[
    batch_size: Int,
    seq_len: Int,
    output_dim: Int,
    OutputLayout: TensorLayout,
    InputLayout: TensorLayout,
    BiasLayout: TensorLayout,
    Engine: TensorEngine,
    dtype: DType = .float32,
](
    output: TileTensor[
        mut=True, dtype, OutputLayout, MutAnyOrigin, Engine=Engine
    ],
    input: TileTensor[
        mut=False, dtype, InputLayout, ImmAnyOrigin, Engine=Engine
    ],
    bias: TileTensor[mut=False, dtype, BiasLayout, ImmAnyOrigin, Engine=Engine],
) where (Engine.element_size == 1):
    """Simple bias addition."""
    comptime assert output.flat_rank == 3

    var batch_idx = block_idx.x
    var seq_idx = block_idx.y
    var out_idx = thread_idx.x

    if batch_idx >= batch_size or seq_idx >= seq_len or out_idx >= output_dim:
        return

    output[Coord(batch_idx, seq_idx, out_idx)] = input[
        batch_idx, seq_idx, out_idx
    ] + rebind[Scalar[dtype]](bias[out_idx])


# ANCHOR_END: add_bias_kernel


# ANCHOR: minimal_fused_forward_kernel_solution
def minimal_fused_kernel[
    batch_size: Int,
    seq_len: Int,
    hidden_dim: Int,
    output_dim: Int,
    OutputLayout: TensorLayout,
    InputLayout: TensorLayout,
    LnParamsLayout: TensorLayout,
    WeightLayout: TensorLayout,
    BiasLayout: TensorLayout,
    Engine: TensorEngine,
    dtype: DType = .float32,
](
    output: TileTensor[
        mut=True, dtype, OutputLayout, MutAnyOrigin, Engine=Engine
    ],
    input: TileTensor[
        mut=False, dtype, InputLayout, ImmAnyOrigin, Engine=Engine
    ],
    ln_weight: TileTensor[
        mut=False, dtype, LnParamsLayout, ImmAnyOrigin, Engine=Engine
    ],
    ln_bias: TileTensor[
        mut=False, dtype, LnParamsLayout, ImmAnyOrigin, Engine=Engine
    ],
    linear_weight: TileTensor[
        mut=False, dtype, WeightLayout, ImmAnyOrigin, Engine=Engine
    ],
    linear_bias: TileTensor[
        mut=False, dtype, BiasLayout, ImmAnyOrigin, Engine=Engine
    ],
) where (Engine.element_size == 1):
    """Minimal fused kernel: one thread per sequence position."""
    comptime assert output.flat_rank == 3

    # Grid: (batch_size, seq_len) - one thread block per sequence position
    # Block: (1,) - single thread per sequence position to avoid redundant computation
    var batch_idx = block_idx.x
    var seq_idx = block_idx.y

    if batch_idx >= batch_size or seq_idx >= seq_len:
        return

    # Step 1: Compute LayerNorm statistics once per sequence position
    var sum_val: Scalar[dtype] = 0
    var sq_sum: Scalar[dtype] = 0

    comptime for h in range(hidden_dim):
        var val = input[batch_idx, seq_idx, h]
        sum_val += rebind[Scalar[dtype]](val)
        sq_sum += rebind[Scalar[dtype]](val * val)

    var mean_val = sum_val / Scalar[dtype](hidden_dim)
    var var_val = (sq_sum / Scalar[dtype](hidden_dim)) - (mean_val * mean_val)
    var inv_std = 1.0 / sqrt(var_val + 1e-5)

    # Step 2: Compute all outputs for this sequence position
    comptime for out_idx in range(output_dim):
        var acc: Scalar[dtype] = 0

        comptime for h in range(hidden_dim):
            var input_val = input[batch_idx, seq_idx, h]
            var normalized = (input_val - mean_val) * inv_std * rebind[
                Scalar[dtype]
            ](ln_weight[h]) + rebind[Scalar[dtype]](ln_bias[h])
            acc += rebind[Scalar[dtype]](normalized * linear_weight[out_idx, h])

        output[Coord(batch_idx, seq_idx, out_idx)] = acc + rebind[
            Scalar[dtype]
        ](linear_bias[out_idx])


# ANCHOR_END: minimal_fused_forward_kernel_solution


# ANCHOR: minimal_fused_backward_kernel_solution
def minimal_fused_kernel_backward[
    batch_size: Int,
    seq_len: Int,
    hidden_dim: Int,
    output_dim: Int,
    GradInputLayout: TensorLayout,
    GradLnWeightLayout: TensorLayout,
    GradLnBiasLayout: TensorLayout,
    GradWeightLayout: TensorLayout,
    GradBiasLayout: TensorLayout,
    GradOutputLayout: TensorLayout,
    InputLayout: TensorLayout,
    LnParamsLayout: TensorLayout,
    WeightLayout: TensorLayout,
    Engine: TensorEngine,
    dtype: DType = .float32,
](
    grad_input: TileTensor[
        mut=True, dtype, GradInputLayout, MutAnyOrigin, Engine=Engine
    ],
    grad_ln_weight: TileTensor[
        mut=True, dtype, GradLnWeightLayout, MutAnyOrigin, Engine=Engine
    ],
    grad_ln_bias: TileTensor[
        mut=True, dtype, GradLnBiasLayout, MutAnyOrigin, Engine=Engine
    ],
    grad_weight: TileTensor[
        mut=True, dtype, GradWeightLayout, MutAnyOrigin, Engine=Engine
    ],
    grad_bias: TileTensor[
        mut=True, dtype, GradBiasLayout, MutAnyOrigin, Engine=Engine
    ],
    grad_output: TileTensor[
        mut=False, dtype, GradOutputLayout, ImmAnyOrigin, Engine=Engine
    ],
    input: TileTensor[
        mut=False, dtype, InputLayout, ImmAnyOrigin, Engine=Engine
    ],
    ln_weight: TileTensor[
        mut=False, dtype, LnParamsLayout, ImmAnyOrigin, Engine=Engine
    ],
    ln_bias: TileTensor[
        mut=False, dtype, LnParamsLayout, ImmAnyOrigin, Engine=Engine
    ],
    linear_weight: TileTensor[
        mut=False, dtype, WeightLayout, ImmAnyOrigin, Engine=Engine
    ],
) where (Engine.element_size == 1):
    """Fused backward kernel: atomics for safe gradient accumulation."""
    comptime assert grad_input.flat_rank == 3
    # Grid: (batch_size, seq_len) - one thread per sequence position
    # Block: (1,) - single thread per sequence position
    var batch_idx = block_idx.x
    var seq_idx = block_idx.y

    if batch_idx >= batch_size or seq_idx >= seq_len:
        return

    # Initialize gradient tensors to zero (block 0,0 only to avoid UB with atomic ops)
    if batch_idx == 0 and seq_idx == 0:
        # Initialize grad_ln_weight and grad_ln_bias
        comptime for h in range(hidden_dim):
            grad_ln_weight.unsafe_ptr().unsafe_offset(h).write(0)
            grad_ln_bias.unsafe_ptr().unsafe_offset(h).write(0)

        # Initialize grad_weight and grad_bias
        comptime for out_idx in range(output_dim):
            grad_bias.unsafe_ptr().unsafe_offset(out_idx).write(0)

            comptime for h in range(hidden_dim):
                grad_weight.unsafe_ptr().unsafe_offset(
                    out_idx * hidden_dim + h
                ).write(0)

    # Note: We cannot use barrier() here as it only synchronizes within a block.
    # The atomic operations will handle synchronization across blocks.

    # Step 1: Recompute forward pass statistics (needed for gradients)
    var sum_val: Scalar[dtype] = 0
    var sq_sum: Scalar[dtype] = 0

    comptime for h in range(hidden_dim):
        var val = input[batch_idx, seq_idx, h]
        sum_val += rebind[Scalar[dtype]](val)
        sq_sum += rebind[Scalar[dtype]](val * val)

    var mean_val = sum_val / Scalar[dtype](hidden_dim)
    var var_val = (sq_sum / Scalar[dtype](hidden_dim)) - (mean_val * mean_val)
    var inv_std = 1.0 / sqrt(var_val + 1e-5)

    # Step 2: Atomically accumulate gradients w.r.t. linear bias
    comptime for out_idx in range(output_dim):
        var grad_bias_ptr = grad_bias.unsafe_ptr().unsafe_offset(out_idx)
        _ = Atomic[Scalar[dtype]].fetch_add(
            grad_bias_ptr,
            rebind[Scalar[dtype]](grad_output[batch_idx, seq_idx, out_idx]),
        )

    # Step 3: Atomically accumulate gradients w.r.t. linear weight
    comptime for out_idx in range(output_dim):
        comptime for h in range(hidden_dim):
            var input_val = input[batch_idx, seq_idx, h]
            var normalized = (input_val - mean_val) * inv_std
            var ln_output_val = normalized * rebind[Scalar[dtype]](
                ln_weight[h]
            ) + rebind[Scalar[dtype]](ln_bias[h])

            # Atomic gradient accumulation for linear weight
            var grad_w = (
                grad_output[batch_idx, seq_idx, out_idx] * ln_output_val
            )
            var grad_weight_ptr = grad_weight.unsafe_ptr().unsafe_offset(
                out_idx * hidden_dim + h
            )
            _ = Atomic.fetch_add(grad_weight_ptr, rebind[Scalar[dtype]](grad_w))

    # Step 4: Atomically accumulate gradients w.r.t. LayerNorm parameters
    comptime for h in range(hidden_dim):
        var input_val = input[batch_idx, seq_idx, h]
        var normalized = (input_val - mean_val) * inv_std

        # Compute gradient w.r.t. LayerNorm output for this h
        var grad_ln_out: Scalar[dtype] = 0

        comptime for out_idx in range(output_dim):
            grad_ln_out = grad_ln_out + rebind[Scalar[dtype]](
                grad_output[batch_idx, seq_idx, out_idx]
                * linear_weight[out_idx, h]
            )

        # Atomic accumulation of LayerNorm parameter gradients
        var grad_ln_weight_ptr = grad_ln_weight.unsafe_ptr().unsafe_offset(h)
        var grad_ln_bias_ptr = grad_ln_bias.unsafe_ptr().unsafe_offset(h)
        _ = Atomic[Scalar[dtype]].fetch_add(
            grad_ln_weight_ptr, rebind[Scalar[dtype]](grad_ln_out * normalized)
        )
        _ = Atomic[Scalar[dtype]].fetch_add(
            grad_ln_bias_ptr, rebind[Scalar[dtype]](grad_ln_out)
        )

    # Step 5: Compute gradients w.r.t. input (LayerNorm backward)
    # Compute sum terms needed for LayerNorm backward
    var sum_grad_normalized: Scalar[dtype] = 0
    var sum_grad_normalized_times_normalized: Scalar[dtype] = 0

    comptime for h in range(hidden_dim):
        var h_input_val = input[batch_idx, seq_idx, h]
        var h_normalized = (h_input_val - mean_val) * inv_std

        var h_grad_ln_out: Scalar[dtype] = 0

        comptime for out_idx in range(output_dim):
            h_grad_ln_out = h_grad_ln_out + rebind[Scalar[dtype]](
                grad_output[batch_idx, seq_idx, out_idx]
                * linear_weight[out_idx, h]
            )

        var h_grad_norm = h_grad_ln_out * rebind[Scalar[dtype]](ln_weight[h])
        sum_grad_normalized = sum_grad_normalized + rebind[Scalar[dtype]](
            h_grad_norm
        )
        sum_grad_normalized_times_normalized = (
            sum_grad_normalized_times_normalized
            + rebind[Scalar[dtype]](h_grad_norm * h_normalized)
        )

    # Compute actual input gradients (no race conditions here - each thread writes to different positions)
    comptime for h in range(hidden_dim):
        var h_input_val = input[batch_idx, seq_idx, h]
        var h_normalized = (h_input_val - mean_val) * inv_std

        var h_grad_ln_out: Scalar[dtype] = 0

        comptime for out_idx in range(output_dim):
            h_grad_ln_out = h_grad_ln_out + rebind[Scalar[dtype]](
                grad_output[batch_idx, seq_idx, out_idx]
                * linear_weight[out_idx, h]
            )

        var h_grad_norm = h_grad_ln_out * rebind[Scalar[dtype]](ln_weight[h])
        grad_input[batch_idx, seq_idx, h] = inv_std * (
            h_grad_norm
            - (sum_grad_normalized / Scalar[dtype](hidden_dim))
            - (
                h_normalized
                * sum_grad_normalized_times_normalized
                / Scalar[dtype](hidden_dim)
            )
        )


# ANCHOR_END: minimal_fused_backward_kernel_solution


@extensibility.register("layernorm_linear")
struct LayerNormLinearCustomOp:
    @staticmethod
    def execute[
        algorithm: StaticString,
        batch_size: Int,
        seq_len: Int,
        hidden_dim: Int,
        output_dim: Int,
        dtype: DType = .float32,
    ](
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        ln_weight: Some[Input & Tensor],
        ln_bias: Some[Input & Tensor],
        linear_weight: Some[Input & Tensor],
        linear_bias: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime input_layout_val = row_major[batch_size, seq_len, hidden_dim]()
        comptime ln_params_layout_val = row_major[hidden_dim]()
        comptime weight_layout_val = row_major[output_dim, hidden_dim]()
        comptime bias_layout_val = row_major[output_dim]()
        comptime output_layout_val = row_major[
            batch_size, seq_len, output_dim
        ]()
        comptime InputLayout = type_of(input_layout_val)
        comptime LnParamsLayout = type_of(ln_params_layout_val)
        comptime WeightLayout = type_of(weight_layout_val)
        comptime BiasLayout = type_of(bias_layout_val)
        comptime OutputLayout = type_of(output_layout_val)

        # Dense arguments can be viewed as TileTensors over their storage.
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(ln_weight), TileTensorable)
        comptime assert conforms_to(type_of(ln_bias), TileTensorable)
        comptime assert conforms_to(type_of(linear_weight), TileTensorable)
        comptime assert conforms_to(type_of(linear_bias), TileTensorable)
        comptime assert type_of(output).rank == 3, "output must be a 3D tensor"
        comptime assert type_of(input).rank == 3, "input must be a 3D tensor"
        comptime assert (
            type_of(ln_weight).rank == 1
        ), "ln_weight must be a 1D tensor"
        comptime assert (
            type_of(ln_bias).rank == 1
        ), "ln_bias must be a 1D tensor"
        comptime assert (
            type_of(linear_weight).rank == 2
        ), "linear_weight must be a 2D tensor"
        comptime assert (
            type_of(linear_bias).rank == 1
        ), "linear_bias must be a 1D tensor"
        var output_tensor = TileTensor(
            ptr=output.to_tile_tensor[dtype]().unsafe_ptr(),
            layout=output_layout_val,
        ).as_unsafe_any_origin()
        var input_tensor = TileTensor(
            ptr=input.to_tile_tensor[dtype]().as_imm().unsafe_ptr(),
            layout=input_layout_val,
        ).as_unsafe_any_origin()
        var ln_weight_tensor = TileTensor(
            ptr=ln_weight.to_tile_tensor[dtype]().as_imm().unsafe_ptr(),
            layout=ln_params_layout_val,
        ).as_unsafe_any_origin()
        var ln_bias_tensor = TileTensor(
            ptr=ln_bias.to_tile_tensor[dtype]().as_imm().unsafe_ptr(),
            layout=ln_params_layout_val,
        ).as_unsafe_any_origin()
        var linear_weight_tensor = TileTensor(
            ptr=linear_weight.to_tile_tensor[dtype]().as_imm().unsafe_ptr(),
            layout=weight_layout_val,
        ).as_unsafe_any_origin()
        var linear_bias_tensor = TileTensor(
            ptr=linear_bias.to_tile_tensor[dtype]().as_imm().unsafe_ptr(),
            layout=bias_layout_val,
        ).as_unsafe_any_origin()

        comptime if ctx.target.is_gpu():
            var gpu_ctx = ctx

            # ANCHOR: layernorm_linear_custom_op
            comptime if algorithm == "fused":
                # fused case - one thread per sequence position
                comptime kernel = minimal_fused_kernel[
                    batch_size,
                    seq_len,
                    hidden_dim,
                    output_dim,
                    OutputLayout,
                    InputLayout,
                    LnParamsLayout,
                    WeightLayout,
                    BiasLayout,
                    output_tensor.Engine,
                ]
                gpu_ctx.enqueue_function[kernel](
                    output_tensor,
                    input_tensor,
                    ln_weight_tensor,
                    ln_bias_tensor,
                    linear_weight_tensor,
                    linear_bias_tensor,
                    grid_dim=(batch_size, seq_len),
                    block_dim=(1,),
                )
            elif algorithm == "unfused":
                # unfused case
                # Create intermediate normalized tensor
                var normalized_buffer = gpu_ctx.enqueue_create_buffer[dtype](
                    batch_size * seq_len * hidden_dim
                )
                var normalized_tensor = TileTensor(
                    normalized_buffer, input_layout_val
                )

                # Step 1: LayerNorm kernel
                comptime kernel = layernorm_kernel[
                    batch_size,
                    seq_len,
                    hidden_dim,
                    InputLayout,
                    InputLayout,
                    LnParamsLayout,
                    normalized_tensor.Engine,
                ]
                gpu_ctx.enqueue_function[kernel](
                    normalized_tensor,
                    input_tensor,
                    ln_weight_tensor,
                    ln_bias_tensor,
                    grid_dim=(batch_size, seq_len),
                    block_dim=hidden_dim,
                )

                # Step 2: Matmul on normalized data
                # (batch_size*seq_len, output_dim) outputs from ((batch*seq, hidden) @ (hidden, output) -> (batch*seq, output) ) with one thread per output
                var total_rows = batch_size * seq_len
                var blocks_y = (
                    total_rows + MATMUL_BLOCK_DIM_XY - 1
                ) // MATMUL_BLOCK_DIM_XY
                var blocks_x = (
                    output_dim + MATMUL_BLOCK_DIM_XY - 1
                ) // MATMUL_BLOCK_DIM_XY

                # Create intermediate result without bias
                var matmul_buffer = gpu_ctx.enqueue_create_buffer[dtype](
                    batch_size * seq_len * output_dim
                )
                var matmul_tensor = TileTensor(matmul_buffer, output_layout_val)

                # Create transposed weight matrix: [output_dim, hidden_dim] -> [hidden_dim, output_dim]
                var transposed_weight_buffer = gpu_ctx.enqueue_create_buffer[
                    dtype
                ](hidden_dim * output_dim)
                comptime transposed_weight_layout = row_major[
                    hidden_dim, output_dim
                ]()
                comptime TransposedWeightLayout = type_of(
                    transposed_weight_layout
                )
                var transposed_weight_tensor = TileTensor(
                    transposed_weight_buffer, transposed_weight_layout
                )

                # Transpose the weight matrix
                var transpose_blocks_x = (
                    hidden_dim + TRANSPOSE_BLOCK_DIM_XY - 1
                ) // TRANSPOSE_BLOCK_DIM_XY
                var transpose_blocks_y = (
                    output_dim + TRANSPOSE_BLOCK_DIM_XY - 1
                ) // TRANSPOSE_BLOCK_DIM_XY
                comptime kernel2 = transpose_kernel[
                    output_dim,
                    hidden_dim,
                    TransposedWeightLayout,
                    WeightLayout,
                    transposed_weight_tensor.Engine,
                ]
                gpu_ctx.enqueue_function[kernel2](
                    transposed_weight_tensor,
                    linear_weight_tensor,
                    grid_dim=(transpose_blocks_x, transpose_blocks_y),
                    block_dim=(TRANSPOSE_BLOCK_DIM_XY, TRANSPOSE_BLOCK_DIM_XY),
                )

                # Reshape tensors for matmul: [batch*seq, hidden] @ [hidden, output] -> [batch*seq, output]
                comptime flat_normalized_layout = row_major[
                    batch_size * seq_len, hidden_dim
                ]()
                comptime FlatNormalizedLayout = type_of(flat_normalized_layout)
                comptime flat_matmul_layout = row_major[
                    batch_size * seq_len, output_dim
                ]()
                comptime FlatMatmulLayout = type_of(flat_matmul_layout)
                var flat_normalized = normalized_tensor.reshape(
                    flat_normalized_layout
                )
                var flat_matmul = matmul_tensor.reshape(flat_matmul_layout)

                comptime kernel3 = matmul_idiomatic_tiled[
                    batch_size * seq_len,
                    output_dim,
                    hidden_dim,
                    FlatMatmulLayout,
                    FlatNormalizedLayout,
                    TransposedWeightLayout,
                    flat_matmul.Engine,
                ]
                gpu_ctx.enqueue_function[kernel3](
                    flat_matmul,
                    flat_normalized.as_imm(),
                    transposed_weight_tensor.as_imm(),
                    grid_dim=(blocks_x, blocks_y),
                    block_dim=(MATMUL_BLOCK_DIM_XY, MATMUL_BLOCK_DIM_XY),
                )

                # Step 3: Add bias - reshape matmul result back to 3D for bias addition
                comptime reshaped_matmul_layout = row_major[
                    batch_size, seq_len, output_dim
                ]()
                comptime ReshapedMatmulLayout = type_of(reshaped_matmul_layout)
                var reshaped_matmul = matmul_tensor.reshape(
                    reshaped_matmul_layout
                )

                comptime kernel4 = add_bias_kernel[
                    batch_size,
                    seq_len,
                    output_dim,
                    OutputLayout,
                    ReshapedMatmulLayout,
                    BiasLayout,
                    output_tensor.Engine,
                ]
                gpu_ctx.enqueue_function[kernel4](
                    output_tensor,
                    reshaped_matmul.as_imm(),
                    linear_bias_tensor,
                    grid_dim=(batch_size, seq_len),
                    block_dim=output_dim,
                )
            # ANCHOR_END: layernorm_linear_custom_op

        elif ctx.target.is_cpu():
            # CPU implementation - always fused (no separate kernels for CPU)
            # Note: CPU doesn't have separate fused vs unfused - both use the same implementation
            for batch in range(batch_size):
                for seq in range(seq_len):
                    # LayerNorm
                    var sum_val: Scalar[dtype] = 0
                    for h in range(hidden_dim):
                        sum_val += input_tensor[batch, seq, h]
                    var mean_val = sum_val / Scalar[dtype](hidden_dim)

                    var var_sum: Scalar[dtype] = 0
                    for h in range(hidden_dim):
                        var diff = input_tensor[batch, seq, h] - mean_val
                        var_sum += diff * diff
                    var var_val = var_sum / Scalar[dtype](hidden_dim)
                    var inv_std = 1.0 / sqrt(var_val + 1e-5)

                    # Apply LayerNorm and Linear in one step (truly fused)
                    for out_idx in range(output_dim):
                        var acc: Scalar[dtype] = 0
                        for h in range(hidden_dim):
                            var input_val = input_tensor[batch, seq, h]
                            var normalized = (
                                input_val - mean_val
                            ) * inv_std * ln_weight_tensor[h] + ln_bias_tensor[
                                h
                            ]
                            acc += normalized * linear_weight_tensor[out_idx, h]
                        output_tensor[batch, seq, out_idx] = (
                            acc + linear_bias_tensor[out_idx]
                        )

        else:
            raise Error("Unsupported target: " + ctx.target.device_kind_label())


# ANCHOR: layernorm_linear_backward_custom_op
@extensibility.register("layernorm_linear_backward")
struct LayerNormLinearBackwardCustomOp:
    @staticmethod
    def execute[
        batch_size: Int,
        seq_len: Int,
        hidden_dim: Int,
        output_dim: Int,
        dtype: DType = .float32,
    ](
        grad_input: Some[Output & Tensor],
        grad_ln_weight: Some[Output & Tensor],
        grad_ln_bias: Some[Output & Tensor],
        grad_weight: Some[Output & Tensor],
        grad_bias: Some[Output & Tensor],
        grad_output: Some[Input & Tensor],
        input: Some[Input & Tensor],
        ln_weight: Some[Input & Tensor],
        ln_bias: Some[Input & Tensor],
        linear_weight: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime input_layout_val = row_major[batch_size, seq_len, hidden_dim]()
        comptime ln_params_layout_val = row_major[hidden_dim]()
        comptime weight_layout_val = row_major[output_dim, hidden_dim]()
        comptime grad_input_layout_val = row_major[
            batch_size, seq_len, hidden_dim
        ]()
        comptime grad_ln_weight_layout_val = row_major[hidden_dim]()
        comptime grad_ln_bias_layout_val = row_major[hidden_dim]()
        comptime grad_weight_layout_val = row_major[output_dim, hidden_dim]()
        comptime grad_bias_layout_val = row_major[output_dim]()
        comptime grad_output_layout_val = row_major[
            batch_size, seq_len, output_dim
        ]()
        comptime GradOutputLayout = type_of(grad_output_layout_val)
        comptime InputLayout = type_of(input_layout_val)
        comptime LnParamsLayout = type_of(ln_params_layout_val)
        comptime WeightLayout = type_of(weight_layout_val)
        comptime GradInputLayout = type_of(grad_input_layout_val)
        comptime GradLnWeightLayout = type_of(grad_ln_weight_layout_val)
        comptime GradLnBiasLayout = type_of(grad_ln_bias_layout_val)
        comptime GradWeightLayout = type_of(grad_weight_layout_val)
        comptime GradBiasLayout = type_of(grad_bias_layout_val)

        # Dense arguments can be viewed as TileTensors over their storage.
        comptime assert conforms_to(type_of(grad_input), TileTensorable)
        comptime assert conforms_to(type_of(grad_ln_weight), TileTensorable)
        comptime assert conforms_to(type_of(grad_ln_bias), TileTensorable)
        comptime assert conforms_to(type_of(grad_weight), TileTensorable)
        comptime assert conforms_to(type_of(grad_bias), TileTensorable)
        comptime assert conforms_to(type_of(grad_output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(ln_weight), TileTensorable)
        comptime assert conforms_to(type_of(ln_bias), TileTensorable)
        comptime assert conforms_to(type_of(linear_weight), TileTensorable)
        comptime assert (
            type_of(grad_input).rank == 3
        ), "grad_input must be a 3D tensor"
        comptime assert (
            type_of(grad_ln_weight).rank == 1
        ), "grad_ln_weight must be a 1D tensor"
        comptime assert (
            type_of(grad_ln_bias).rank == 1
        ), "grad_ln_bias must be a 1D tensor"
        comptime assert (
            type_of(grad_weight).rank == 2
        ), "grad_weight must be a 2D tensor"
        comptime assert (
            type_of(grad_bias).rank == 1
        ), "grad_bias must be a 1D tensor"
        comptime assert (
            type_of(grad_output).rank == 3
        ), "grad_output must be a 3D tensor"
        comptime assert type_of(input).rank == 3, "input must be a 3D tensor"
        comptime assert (
            type_of(ln_weight).rank == 1
        ), "ln_weight must be a 1D tensor"
        comptime assert (
            type_of(ln_bias).rank == 1
        ), "ln_bias must be a 1D tensor"
        comptime assert (
            type_of(linear_weight).rank == 2
        ), "linear_weight must be a 2D tensor"
        var grad_input_tensor = TileTensor(
            ptr=grad_input.to_tile_tensor[dtype]().unsafe_ptr(),
            layout=grad_input_layout_val,
        ).as_unsafe_any_origin()
        var grad_ln_weight_tensor = TileTensor(
            ptr=grad_ln_weight.to_tile_tensor[dtype]().unsafe_ptr(),
            layout=grad_ln_weight_layout_val,
        ).as_unsafe_any_origin()
        var grad_ln_bias_tensor = TileTensor(
            ptr=grad_ln_bias.to_tile_tensor[dtype]().unsafe_ptr(),
            layout=grad_ln_bias_layout_val,
        ).as_unsafe_any_origin()
        var grad_weight_tensor = TileTensor(
            ptr=grad_weight.to_tile_tensor[dtype]().unsafe_ptr(),
            layout=grad_weight_layout_val,
        ).as_unsafe_any_origin()
        var grad_bias_tensor = TileTensor(
            ptr=grad_bias.to_tile_tensor[dtype]().unsafe_ptr(),
            layout=grad_bias_layout_val,
        ).as_unsafe_any_origin()
        var grad_output_tensor = TileTensor(
            ptr=grad_output.to_tile_tensor[dtype]().as_imm().unsafe_ptr(),
            layout=grad_output_layout_val,
        ).as_unsafe_any_origin()
        var input_tensor = TileTensor(
            ptr=input.to_tile_tensor[dtype]().as_imm().unsafe_ptr(),
            layout=input_layout_val,
        ).as_unsafe_any_origin()
        var ln_weight_tensor = TileTensor(
            ptr=ln_weight.to_tile_tensor[dtype]().as_imm().unsafe_ptr(),
            layout=ln_params_layout_val,
        ).as_unsafe_any_origin()
        var ln_bias_tensor = TileTensor(
            ptr=ln_bias.to_tile_tensor[dtype]().as_imm().unsafe_ptr(),
            layout=ln_params_layout_val,
        ).as_unsafe_any_origin()
        var linear_weight_tensor = TileTensor(
            ptr=linear_weight.to_tile_tensor[dtype]().as_imm().unsafe_ptr(),
            layout=weight_layout_val,
        ).as_unsafe_any_origin()

        comptime if ctx.target.is_gpu():
            var gpu_ctx = ctx

            # Launch backward kernel
            comptime kernel = minimal_fused_kernel_backward[
                batch_size,
                seq_len,
                hidden_dim,
                output_dim,
                GradInputLayout,
                GradLnWeightLayout,
                GradLnBiasLayout,
                GradWeightLayout,
                GradBiasLayout,
                GradOutputLayout,
                InputLayout,
                LnParamsLayout,
                WeightLayout,
                grad_input_tensor.Engine,
            ]
            gpu_ctx.enqueue_function[kernel](
                grad_input_tensor,
                grad_ln_weight_tensor,
                grad_ln_bias_tensor,
                grad_weight_tensor,
                grad_bias_tensor,
                grad_output_tensor,
                input_tensor,
                ln_weight_tensor,
                ln_bias_tensor,
                linear_weight_tensor,
                grid_dim=(batch_size, seq_len),
                block_dim=(1,),
            )

            # Note: Parameter gradients (ln_weight, ln_bias, linear_weight, bias) are not computed in this kernel
            # This is a simplified version that only computes input gradients to avoid race conditions

        elif ctx.target.is_cpu():
            # CPU implementation - same logic as GPU but in CPU loops
            # Initialize gradients to zero
            for batch in range(batch_size):
                for seq in range(seq_len):
                    for h in range(hidden_dim):
                        grad_input_tensor[batch, seq, h] = 0.0

            for h in range(hidden_dim):
                grad_ln_weight_tensor[h] = 0.0
                grad_ln_bias_tensor[h] = 0.0

            for out_idx in range(output_dim):
                grad_bias_tensor[out_idx] = 0.0
                for h in range(hidden_dim):
                    grad_weight_tensor[out_idx, h] = 0.0

            # Compute gradients - same algorithm as GPU kernel
            for batch in range(batch_size):
                for seq in range(seq_len):
                    # Recompute forward pass statistics
                    var sum_val: Scalar[dtype] = 0
                    for h in range(hidden_dim):
                        sum_val += input_tensor[batch, seq, h]
                    var mean_val = sum_val / Scalar[dtype](hidden_dim)

                    var var_sum: Scalar[dtype] = 0
                    for h in range(hidden_dim):
                        var diff = input_tensor[batch, seq, h] - mean_val
                        var_sum += diff * diff
                    var var_val = var_sum / Scalar[dtype](hidden_dim)
                    var inv_std = 1.0 / sqrt(var_val + 1e-5)

                    # Gradient w.r.t. linear bias
                    for out_idx in range(output_dim):
                        grad_bias_tensor[out_idx] = (
                            grad_bias_tensor[out_idx]
                            + grad_output_tensor[batch, seq, out_idx]
                        )

                    # Gradient w.r.t. linear weight
                    for out_idx in range(output_dim):
                        for h in range(hidden_dim):
                            var input_val = input_tensor[batch, seq, h]
                            var normalized = (input_val - mean_val) * inv_std
                            var ln_output_val = (
                                normalized * ln_weight_tensor[h]
                                + ln_bias_tensor[h]
                            )
                            grad_weight_tensor[out_idx, h] = (
                                grad_weight_tensor[out_idx, h]
                                + grad_output_tensor[batch, seq, out_idx]
                                * ln_output_val
                            )

                    # Gradient w.r.t. LayerNorm parameters
                    for h in range(hidden_dim):
                        var input_val = input_tensor[batch, seq, h]
                        var normalized = (input_val - mean_val) * inv_std

                        var grad_ln_out: Scalar[dtype] = 0
                        for out_idx in range(output_dim):
                            grad_ln_out = grad_ln_out + (
                                grad_output_tensor[batch, seq, out_idx]
                                * linear_weight_tensor[out_idx, h]
                            )

                        grad_ln_weight_tensor[h] = (
                            grad_ln_weight_tensor[h] + grad_ln_out * normalized
                        )
                        grad_ln_bias_tensor[h] = (
                            grad_ln_bias_tensor[h] + grad_ln_out
                        )

                    # Gradient w.r.t. input (LayerNorm backward)
                    var sum_grad_normalized: Scalar[dtype] = 0
                    var sum_grad_normalized_times_normalized: Scalar[dtype] = 0

                    for h in range(hidden_dim):
                        var input_val = input_tensor[batch, seq, h]
                        var normalized = (input_val - mean_val) * inv_std

                        var grad_ln_out: Scalar[dtype] = 0
                        for out_idx in range(output_dim):
                            grad_ln_out = grad_ln_out + (
                                grad_output_tensor[batch, seq, out_idx]
                                * linear_weight_tensor[out_idx, h]
                            )

                        var grad_norm = grad_ln_out * ln_weight_tensor[h]
                        sum_grad_normalized = sum_grad_normalized + grad_norm
                        sum_grad_normalized_times_normalized = (
                            sum_grad_normalized_times_normalized
                            + grad_norm * normalized
                        )

                    for h in range(hidden_dim):
                        var input_val = input_tensor[batch, seq, h]
                        var normalized = (input_val - mean_val) * inv_std

                        var grad_ln_out: Scalar[dtype] = 0
                        for out_idx in range(output_dim):
                            grad_ln_out = grad_ln_out + (
                                grad_output_tensor[batch, seq, out_idx]
                                * linear_weight_tensor[out_idx, h]
                            )

                        var grad_norm = grad_ln_out * ln_weight_tensor[h]
                        grad_input_tensor[batch, seq, h] = inv_std * (
                            grad_norm
                            - (sum_grad_normalized / Scalar[dtype](hidden_dim))
                            - (
                                normalized
                                * sum_grad_normalized_times_normalized
                                / Scalar[dtype](hidden_dim)
                            )
                        )

        else:
            raise Error("Unsupported target: " + ctx.target.device_kind_label())


# ANCHOR_END: layernorm_linear_backward_custom_op
