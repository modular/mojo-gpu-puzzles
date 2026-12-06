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
from std.math import ceildiv
from max.gpu import thread_idx, block_idx, block_dim, grid_dim
from max.gpu.sync import barrier
from max.gpu.host import DeviceContext
from layout import TileTensor, Coord
from layout.tensor_engine import TensorEngine
from layout.layout import row_major, TensorLayout
from std.sys import argv
from std.testing import assert_equal

comptime THREADS_PER_BLOCK = 256


# ANCHOR: embedding_kernel_coalesced_solution
def embedding_kernel_coalesced[
    batch_size: Int,
    seq_len: Int,
    vocab_size: Int,
    embed_dim: Int,
    OutLayout: TensorLayout,
    IndicesLayout: TensorLayout,
    WeightsLayout: TensorLayout,
    Engine: TensorEngine,
    dtype: DType = .float32,
](
    output: TileTensor[mut=True, dtype, OutLayout, MutAnyOrigin, Engine=Engine],
    indices: TileTensor[
        mut=False, .int32, IndicesLayout, ImmAnyOrigin, Engine=Engine
    ],
    weights: TileTensor[
        mut=False, dtype, WeightsLayout, ImmAnyOrigin, Engine=Engine
    ],
) where (Engine.element_size == 1):
    """
    Memory-coalescing focused embedding kernel.

    Key insight: The bottleneck is memory access patterns, not computation.
    - Each thread handles one (batch, seq, embed) position
    - Simple 1D grid for maximum simplicity and correctness
    - Focus on getting memory access right first
    """
    comptime assert output.flat_rank == 3

    # Simple 1D indexing - each thread = one output element
    var global_idx = block_idx.x * block_dim.x + thread_idx.x
    var total_elements = batch_size * seq_len * embed_dim

    if global_idx >= total_elements:
        return

    # Convert to (batch, seq, embed) coordinates
    var batch_idx, remaining = divmod(global_idx, (seq_len * embed_dim))
    var seq_idx, embed_idx = divmod(remaining, embed_dim)

    # Get token index
    var token_idx_val = Int(indices[batch_idx, seq_idx])

    # Simple, correct assignment
    if token_idx_val >= 0 and token_idx_val < vocab_size:
        output[batch_idx, seq_idx, embed_idx] = weights[
            token_idx_val, embed_idx
        ]
    else:
        output[batch_idx, seq_idx, embed_idx] = 0


# ANCHOR_END: embedding_kernel_coalesced_solution


# ANCHOR: embedding_kernel_2d_solution
def embedding_kernel_2d[
    batch_size: Int,
    seq_len: Int,
    vocab_size: Int,
    embed_dim: Int,
    OutLayout: TensorLayout,
    IndicesLayout: TensorLayout,
    WeightsLayout: TensorLayout,
    Engine: TensorEngine,
    dtype: DType = .float32,
](
    output: TileTensor[mut=True, dtype, OutLayout, MutAnyOrigin, Engine=Engine],
    indices: TileTensor[
        mut=False, .int32, IndicesLayout, ImmAnyOrigin, Engine=Engine
    ],
    weights: TileTensor[
        mut=False, dtype, WeightsLayout, ImmAnyOrigin, Engine=Engine
    ],
) where (Engine.element_size == 1):
    """
    2D grid non-coalesced embedding kernel.

    Non-optimal approach for comparison:
    - 2D grid: (batch*seq, embed_dim)
    - More complex indexing
    - Potentially worse memory access patterns
    """
    comptime assert output.flat_rank == 3

    # 2D grid indexing
    var batch_seq_idx = block_idx.x * block_dim.x + thread_idx.x
    var embed_idx = block_idx.y * block_dim.y + thread_idx.y

    var total_positions = batch_size * seq_len

    # Bounds check
    if batch_seq_idx >= total_positions or embed_idx >= embed_dim:
        return

    # Convert to (batch, seq) coordinates
    var batch_idx, seq_idx = divmod(batch_seq_idx, seq_len)

    # Get token index
    var token_idx_val = Int(indices[batch_idx, seq_idx])

    # Assignment with 2D grid pattern
    if token_idx_val >= 0 and token_idx_val < vocab_size:
        output[batch_idx, seq_idx, embed_idx] = weights[
            token_idx_val, embed_idx
        ]
    else:
        output[batch_idx, seq_idx, embed_idx] = 0


# ANCHOR_END: embedding_kernel_2d_solution

# ANCHOR: embedding_custom_op_solution
import extensibility

from extensibility import Input, Output, Tensor, TileTensorable


@extensibility.register("embedding")
struct EmbeddingCustomOp:
    @staticmethod
    def execute[
        batch_size: Int,
        seq_len: Int,
        vocab_size: Int,
        embed_dim: Int,
    ](
        output: Some[Output & Tensor],  # [batch_size, seq_len, embed_dim]
        indices: Some[Input & Tensor],  # [batch_size, seq_len]
        weights: Some[Input & Tensor],  # [vocab_size, embed_dim]
        ctx: DeviceContext,
    ) raises:
        # Dense arguments can be viewed as TileTensors over their storage.
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(indices), TileTensorable)
        comptime assert conforms_to(type_of(weights), TileTensorable)
        comptime assert type_of(output).rank == 3, "output must be a 3D tensor"
        comptime assert (
            type_of(indices).rank == 2
        ), "indices must be a 2D tensor"
        comptime assert (
            type_of(weights).rank == 2
        ), "weights must be a 2D tensor"
        var output_tensor = TileTensor(
            ptr=output.to_tile_tensor[.float32]().unsafe_ptr(),
            layout=row_major[batch_size, seq_len, embed_dim](),
        ).as_unsafe_any_origin()
        var indices_tensor = TileTensor(
            ptr=indices.to_tile_tensor[.int32]().as_imm().unsafe_ptr(),
            layout=row_major[batch_size, seq_len](),
        ).as_unsafe_any_origin()
        var weights_tensor = TileTensor(
            ptr=weights.to_tile_tensor[.float32]().as_imm().unsafe_ptr(),
            layout=row_major[vocab_size, embed_dim](),
        ).as_unsafe_any_origin()
        comptime if ctx.target.is_gpu():
            var gpu_ctx = ctx

            # Calculate 1D grid dimensions (matching kernel's flat indexing)
            var total_elements = batch_size * seq_len * embed_dim
            var blocks = max(1, ceildiv(total_elements, THREADS_PER_BLOCK))

            # Compile and launch optimized kernel
            comptime kernel = embedding_kernel_coalesced[
                batch_size,
                seq_len,
                vocab_size,
                embed_dim,
                output_tensor.LayoutType,
                indices_tensor.LayoutType,
                weights_tensor.LayoutType,
                output_tensor.Engine,
                .float32,
            ]

            var compiled_kernel = gpu_ctx.compile_function[kernel]()

            gpu_ctx.enqueue_function(
                compiled_kernel,
                output_tensor,
                indices_tensor,
                weights_tensor,
                grid_dim=(blocks,),
                block_dim=(THREADS_PER_BLOCK,),
            )

        elif ctx.target.is_cpu():
            for batch in range(batch_size):
                for seq in range(seq_len):
                    var token_idx_val = Int(indices_tensor[batch, seq])
                    if token_idx_val >= 0 and token_idx_val < vocab_size:
                        for emb in range(embed_dim):
                            output_tensor[
                                Coord(batch, seq, emb)
                            ] = weights_tensor[token_idx_val, emb]
        else:
            raise Error("Unsupported target: " + ctx.target.device_kind_label())


# ANCHOR_END: embedding_custom_op_solution


# ANCHOR: embedding_2d_custom_op_solution
@extensibility.register("embedding_2d")
struct Embedding2DCustomOp:
    @staticmethod
    def execute[
        batch_size: Int,
        seq_len: Int,
        vocab_size: Int,
        embed_dim: Int,
    ](
        output: Some[Output & Tensor],  # [batch_size, seq_len, embed_dim]
        indices: Some[Input & Tensor],  # [batch_size, seq_len]
        weights: Some[Input & Tensor],  # [vocab_size, embed_dim]
        ctx: DeviceContext,
    ) raises:
        # Dense arguments can be viewed as TileTensors over their storage.
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(indices), TileTensorable)
        comptime assert conforms_to(type_of(weights), TileTensorable)
        comptime assert type_of(output).rank == 3, "output must be a 3D tensor"
        comptime assert (
            type_of(indices).rank == 2
        ), "indices must be a 2D tensor"
        comptime assert (
            type_of(weights).rank == 2
        ), "weights must be a 2D tensor"
        var output_tensor = TileTensor(
            ptr=output.to_tile_tensor[.float32]().unsafe_ptr(),
            layout=row_major[batch_size, seq_len, embed_dim](),
        ).as_unsafe_any_origin()
        var indices_tensor = TileTensor(
            ptr=indices.to_tile_tensor[.int32]().as_imm().unsafe_ptr(),
            layout=row_major[batch_size, seq_len](),
        ).as_unsafe_any_origin()
        var weights_tensor = TileTensor(
            ptr=weights.to_tile_tensor[.float32]().as_imm().unsafe_ptr(),
            layout=row_major[vocab_size, embed_dim](),
        ).as_unsafe_any_origin()
        comptime if ctx.target.is_gpu():
            var gpu_ctx = ctx

            # Calculate 2D grid dimensions for non-coalesced access
            var total_positions = batch_size * seq_len
            comptime BLOCK_X = 16  # batch*seq dimension
            comptime BLOCK_Y = 16  # embed dimension
            var blocks_x = max(1, ceildiv(total_positions, BLOCK_X))
            var blocks_y = max(1, ceildiv(embed_dim, BLOCK_Y))

            # Compile and launch 2D kernel
            comptime kernel = embedding_kernel_2d[
                batch_size,
                seq_len,
                vocab_size,
                embed_dim,
                output_tensor.LayoutType,
                indices_tensor.LayoutType,
                weights_tensor.LayoutType,
                output_tensor.Engine,
                .float32,
            ]

            var compiled_kernel = gpu_ctx.compile_function[kernel]()

            gpu_ctx.enqueue_function(
                compiled_kernel,
                output_tensor,
                indices_tensor,
                weights_tensor,
                grid_dim=(blocks_x, blocks_y),
                block_dim=(BLOCK_X, BLOCK_Y),
            )

        elif ctx.target.is_cpu():
            # Same CPU fallback as 1D version
            for batch in range(batch_size):
                for seq in range(seq_len):
                    var token_idx_val = Int(indices_tensor[batch, seq])
                    if token_idx_val >= 0 and token_idx_val < vocab_size:
                        for emb in range(embed_dim):
                            output_tensor[
                                Coord(batch, seq, emb)
                            ] = weights_tensor[token_idx_val, emb]
        else:
            raise Error("Unsupported target: " + ctx.target.device_kind_label())


# ANCHOR_END: embedding_2d_custom_op_solution
