import tilefish
from tilefish import Tensor, bf16, f32
from model import D, T, rmsnorm

try:
    @tilefish.graph
    def wrong_width(x: Tensor[T, 256, bf16], w: Tensor[D, bf16]):
        return rmsnorm(x, w)
except tilefish.TilefishTypeError as e:
    print(e)

try:
    @tilefish.graph
    def wrong_dtype(x: Tensor[T, D, f32], w: Tensor[D, bf16]):
        return rmsnorm(x, w)
except tilefish.TilefishTypeError as e:
    print(e)

try:
    @tilefish.graph
    def no_promotion(x: Tensor[T, D, bf16], w: Tensor[D, f32]):
        return x + w
except tilefish.TilefishTypeError as e:
    print(e)
