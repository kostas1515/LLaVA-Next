import torch
import torch.nn as nn
import deepspeed

class UniRect_static(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, lambda_param, kappa_param):
        # normal forward pass
        input, lambda_param, kappa_param = input.detach(), lambda_param.detach(), kappa_param.detach()

        p  = torch.exp((1/lambda_param) * torch.nn.functional.softplus(kappa_param*input -torch.log(lambda_param), beta=-1.0, threshold=20))
        # p = torch.sigmoid(kappa_param * input - torch.log(lambda_param)) ** (1 / lambda_param)
        ctx.save_for_backward(input, lambda_param, kappa_param, p)
        out = p * input

        return out

    @staticmethod
    def backward(ctx, grad_output):
        input, lambda_param, kappa_param, p = ctx.saved_tensors

        sigmoidal_coeff = (input * p) / (lambda_param + torch.exp(kappa_param * input))

        part_grad_kappa = input * sigmoidal_coeff
        part_grad_lambda = -sigmoidal_coeff / lambda_param
        part_grad_input = kappa_param * sigmoidal_coeff + p

        grad_input = grad_output * part_grad_input
        grad_lambda = grad_output * part_grad_lambda
        grad_kappa = grad_output * part_grad_kappa

        return grad_input, grad_lambda, grad_kappa


class UniRect(nn.Module):
    __constants__ = ['num_parameters']
    num_parameters: int

    def __init__(self, num_parameters: int = 1,lambda_init=(0.8,1.2),kappa_init=(0.8,1.2),device=None, dtype=None, jitter=False) -> None:
        factory_kwargs = {'device': device, 'dtype': dtype}
        self.num_parameters = num_parameters
        super().__init__()
        lambda_param = torch.nn.init.uniform_(torch.empty(self.num_parameters, **factory_kwargs),a=lambda_init[0],b=lambda_init[1])
        kappa_param = torch.nn.init.uniform_(torch.empty(self.num_parameters, **factory_kwargs),a=kappa_init[0],b=kappa_init[1])
        self.jitter = jitter
        # print(f'AGLU initialised with {2*self.num_parameters} parameters')
        if (lambda_param is not None) & (kappa_param is not None):
            if self.num_parameters>1:
                self.lambda_param = nn.Parameter(lambda_param.unsqueeze(0).unsqueeze(0))
                self.kappa_param = nn.Parameter(kappa_param.unsqueeze(0).unsqueeze(0))
            else:
                self.lambda_param = nn.Parameter(lambda_param)
                self.kappa_param = nn.Parameter(kappa_param)
            # print(f'AGLU initialised with {2*self.num_parameters} parameters')
        else:
            print(f'Pretrained model return with None l,k parameters')
            pass

        

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.jitter is True:
            jitter_l = (torch.randn_like(self.lambda_param,requires_grad=True) / 100.0)
            jitter_k = (torch.randn_like(self.kappa_param,requires_grad=True) / 100.0)
        else:
            jitter_l = 0
            jitter_k = 0
        lambda_param = torch.clamp(self.lambda_param + jitter_l,min=1e-8)
        out = UniRect_static.apply(input, lambda_param, self.kappa_param + jitter_k)

        return out

    def extra_repr(self) -> str:
        return 'num_parameters={}'.format(2*self.num_parameters)