from torch.autograd import Function
import torch

try:
    import adaptive_conv_cuda_impl as cuda_impl
except ImportError:  # CPU-only build (e.g. macOS)
    cuda_impl = None
import adaptive_conv_cpp_impl as cpp_impl

torch.manual_seed(42)


def _adaptive_conv_forward_cpu(input, filters, chunk=32):
    """Vectorized CPU forward, equivalent to cpp_impl.forward but far faster.

    out[b, c, h, w] = sum_ij filters[b, h, w, i, j] * input[b, c, h + i, w + j]
    """
    b, h_out, w_out, k, _ = filters.shape
    c = input.shape[1]
    f = filters.reshape(b, h_out, w_out, k * k).permute(0, 3, 1, 2).unsqueeze(1)  # B,1,K*K,H,W
    out = input.new_empty(b, c, h_out, w_out)
    for c0 in range(0, c, chunk):
        x = input[:, c0:c0 + chunk]
        cols = torch.nn.functional.unfold(x, k)  # B, Cc*K*K, H*W
        cols = cols.view(b, x.shape[1], k * k, h_out, w_out)
        out[:, c0:c0 + chunk] = (cols * f).sum(2)
    return out


class AdaptiveConv(Function):

    @staticmethod
    def forward(ctx, input, filters):
        ctx.save_for_backward(filters, input)
        b, h2, w2, f1, f2 = filters.shape
        assert f1 == f2

        if input.is_cuda:
            assert filters.is_cuda
            result = cuda_impl.forward(input, filters)
        else:
            result = _adaptive_conv_forward_cpu(input, filters)

        return result

    @staticmethod
    def backward(ctx, grad_output):
        filters, input = ctx.saved_tensors
        grad_input = grad_filters = None
        b, h2, w2, f1, f2 = filters.shape
        assert f1 == f2

        grad_output = grad_output.contiguous()
        if grad_output.is_cuda:
            assert input.is_cuda
            assert filters.is_cuda
            if ctx.needs_input_grad[0]:
                grad_input = cuda_impl.grad_input(grad_output, filters)
            if ctx.needs_input_grad[1]:
                grad_filters = cuda_impl.grad_filters(grad_output, input)
        else:
            if ctx.needs_input_grad[0]:
                grad_input = cpp_impl.grad_input(grad_output, filters)
            if ctx.needs_input_grad[1]:
                grad_filters = cpp_impl.grad_filters(grad_output, input)

        return grad_input, grad_filters
