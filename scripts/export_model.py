import torch
import torchvision.models as models
import os

def export_model():
    print("Loading pre-trained ResNet18 model...")
    # Using older generic loading for safety, but models.resnet18(weights=...) is the newer standard.
    # We will use pretrained=True here and catch warnings.
    model = models.resnet18(pretrained=True)
    model.eval()

    # Create dummy input based on our preprocessing config (Batch Size 1, Channels 3, 224x224)
    dummy_input = torch.randn(1, 3, 224, 224)

    os.makedirs("models", exist_ok=True)

    # 1. Export to TorchScript (For Option A - Resume Grade LibTorch inference)
    ts_path = "models/resnet18_scripted.pt"
    print(f"Exporting TorchScript model to {ts_path}...")
    script_model = torch.jit.trace(model, dummy_input)
    script_model.save(ts_path)
    print("TorchScript export successful.")

    # 2. Export to ONNX (For Option B - Mac friendly OpenCV DNN inference)
    onnx_path = "models/resnet18.onnx"
    print(f"Exporting ONNX model to {onnx_path}...")
    torch.onnx.export(
        model,               
        dummy_input,         
        onnx_path,   
        export_params=True,  
        opset_version=12,    
        do_constant_folding=True, 
        input_names=['input'],    
        output_names=['output'],  
    )
    print("ONNX export successful.")

if __name__ == "__main__":
    export_model()
