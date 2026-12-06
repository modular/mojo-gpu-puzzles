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
# same as p15/op/conv1d.mojo
from max.gpu import thread_idx, block_idx, block_dim
from max.gpu.sync import barrier
from max.gpu.host import DeviceContext
from layout import Coord, TileTensor
from layout.tensor_engine import TensorEngine
from layout.layout import row_major, TensorLayout
from layout.tile_tensor import stack_allocation
from std.sys import argv
from std.testing import assert_equal

comptime TPB = 15
comptime BLOCKS_PER_GRID = (2, 1)


def conv1d_kernel[
    input_size: Int,
    conv_size: Int,
    OutLayout: TensorLayout,
    InLayout: TensorLayout,
    ConvLayout: TensorLayout,
    Engine: TensorEngine,
    dtype: DType = .float32,
](
    output: TileTensor[mut=True, dtype, OutLayout, MutAnyOrigin, Engine=Engine],
    input: TileTensor[mut=False, dtype, InLayout, ImmAnyOrigin, Engine=Engine],
    kernel: TileTensor[
        mut=False, dtype, ConvLayout, ImmAnyOrigin, Engine=Engine
    ],
) where (Engine.element_size == 1):
    var global_i = block_dim.x * block_idx.x + thread_idx.x
    var local_i = thread_idx.x
    # first: need to account for padding
    var shared_a = stack_allocation[dtype=dtype, address_space=.shared](
        row_major[TPB + conv_size - 1]()
    )
    var shared_b = stack_allocation[dtype=dtype, address_space=.shared](
        row_major[conv_size]()
    )
    if global_i < input_size:
        shared_a[local_i] = rebind[Scalar[dtype]](input[global_i])

    # second: load elements needed for convolution at block boundary
    if local_i < conv_size - 1:
        # indices from next block
        var next_idx = global_i + TPB
        if next_idx < input_size:
            shared_a[TPB + local_i] = rebind[Scalar[dtype]](input[next_idx])
        else:
            # Initialize out-of-bounds elements to 0 to avoid reading from uninitialized memory
            # which is an undefined behavior
            shared_a[TPB + local_i] = 0

    if local_i < conv_size:
        shared_b[local_i] = rebind[Scalar[dtype]](kernel[local_i])

    barrier()

    if global_i < input_size:
        var local_sum: Scalar[dtype] = 0

        comptime for j in range(conv_size):
            if local_i + j < TPB + conv_size - 1:
                local_sum += shared_a[local_i + j] * shared_b[j]

        output.store[1](Coord(global_i), local_sum)


import extensibility

from extensibility import Input, Output, Tensor, TileTensorable
from max.gpu.host import DeviceBuffer


@extensibility.register("conv1d")
struct Conv1DCustomOp:
    @staticmethod
    def execute[
        input_size: Int,
        conv_size: Int,
        dtype: DType = .float32,
    ](
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        kernel: Some[Input & Tensor],
        # the context is needed for some GPU calls
        ctx: DeviceContext,
    ) raises:
        # Dense arguments can be viewed as TileTensors over their storage.
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(kernel), TileTensorable)
        comptime assert type_of(output).rank == 1, "output must be a 1D tensor"
        comptime assert type_of(input).rank == 1, "input must be a 1D tensor"
        comptime assert type_of(kernel).rank == 1, "kernel must be a 1D tensor"
        var out_tensor = TileTensor(
            ptr=output.to_tile_tensor[dtype]().unsafe_ptr(),
            layout=row_major[input_size](),
        ).as_unsafe_any_origin()
        var input_tensor = TileTensor(
            ptr=input.to_tile_tensor[dtype]().as_imm().unsafe_ptr(),
            layout=row_major[input_size](),
        ).as_unsafe_any_origin()
        var kernel_tensor = TileTensor(
            ptr=kernel.to_tile_tensor[dtype]().as_imm().unsafe_ptr(),
            layout=row_major[conv_size](),
        ).as_unsafe_any_origin()
        comptime if ctx.target.is_gpu():
            var gpu_ctx = ctx
            # making sure the output tensor is zeroed out before the kernel is called
            gpu_ctx.enqueue_memset(
                DeviceBuffer[dtype](
                    gpu_ctx,
                    out_tensor.unsafe_ptr(),
                    input_size,
                    owning=False,
                ),
                0,
            )
            # ANCHOR: conv1d_custom_op_solution
            comptime kernel = conv1d_kernel[
                input_size,
                conv_size,
                out_tensor.LayoutType,
                input_tensor.LayoutType,
                kernel_tensor.LayoutType,
                out_tensor.Engine,
            ]

            gpu_ctx.enqueue_function[kernel](
                out_tensor,
                input_tensor,
                kernel_tensor,
                grid_dim=BLOCKS_PER_GRID,
                block_dim=(TPB, 1),
            )
            # ANCHOR_END: conv1d_custom_op_solution
        elif ctx.target.is_cpu():
            # we can fallback to CPU
            pass
        else:
            raise Error("Unsupported target: " + ctx.target.device_kind_label())
