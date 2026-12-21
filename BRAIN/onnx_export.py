import torch
from atariU_architectures import AtariU_V0

model_9x9 = AtariU_V0(input_shape=17, BOARD_SIZE=9)
model_13x13 = AtariU_V0(input_shape=17, BOARD_SIZE=13)
model_19x19 = AtariU_V0(input_shape=17, BOARD_SIZE=19)

model_9x9.load_state_dict(torch.load(f=f"models_9x9/AtariU_9x9_V1_self_play_0.pt"))
model_13x13.load_state_dict(torch.load(f="models_13x13/AtariU_13x13_V1_self_play_0.pt"))
model_19x19.load_state_dict(torch.load(f=f"models_19x19/AtariU_19x19_V0_0.pt"))

model_9x9.eval()
model_13x13.eval()
model_19x19.eval()

input_tensor_9x9 = torch.rand(size=(1, 17, 9, 9), dtype=torch.float32)
input_tensor_13x13 = torch.rand(size=(1, 17, 13, 13), dtype=torch.float32)
input_tensor_19x19 = torch.rand(size=(1, 17, 19, 19), dtype=torch.float32)

torch.onnx.export(model_9x9,
                    (input_tensor_9x9,),
                    "AtariU_9x9.onnx",
                    input_names=["input_9x9"],
                    output_names=["policy", "value"],
                    dynamo=True)

torch.onnx.export(model_13x13,
                    (input_tensor_13x13,),
                    "AtariU_13x13.onnx",
                    input_names=["input_13x13"],
                    output_names=["policy", "value"],
                    dynamo=True)

torch.onnx.export(model_19x19,
                    (input_tensor_19x19,),
                    "AtariU_19x19.onnx",
                    input_names=["input_19x19"],
                    output_names=["policy", "value"],
                    dynamo=True)