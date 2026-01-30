import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import numpy as np
import matplotlib.pyplot as plt
import cv2

# Grad-Attention Rollout Implementation
class GradAttentionRollout:
    def __init__(self, model, attention_layer_name='attn'):
        self.model = model
        self.attention_layer_name = attention_layer_name
        self.attention_weights = []
        self.gradients = []
        
        self.hooks = []
        self.register_hooks()
    
    def register_hooks(self):
        for name, module in self.model.named_modules():
            if 'attn' in name.lower() and hasattr(module, 'attn_weights'):
                self.hooks.append(module.register_forward_hook(self.save_attention_hook))
                self.hooks.append(module.attn_weights.register_hook(self.save_gradient_hook))
    
    def save_attention_hook(self, module, input, output):
        self.attention_weights.append(module.attn_weights)
    
    def save_gradient_hook(self, grad):
        self.gradients.append(grad)
    
    def rollout(self, input_tensor, target_class=None):
        self.attention_weights = []
        self.gradients = []
        
        # Forward pass
        output = self.model(input_tensor)
        
        if target_class is None:
            target_class = output.argmax(dim=1)
        
        # Backward pass
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot)
        
        # Compute rollout
        with torch.no_grad():
            num_blocks = len(self.attention_weights)
            rollout_result = torch.eye(self.attention_weights[0].shape[-1])
            
            for i, (attention, grad) in enumerate(zip(self.attention_weights, self.gradients)):
                # Grad-CAM like weighting
                weights = grad.mean(dim=(1, 2), keepdim=True)  # Average over heads and tokens
                cam = attention * weights
                cam = cam.clamp(min=0).mean(dim=1)  # Average over heads
                
                # Add residual connection
                cam = cam + torch.eye(cam.shape[-1]).to(cam.device)
                cam = cam / cam.sum(dim=-1, keepdim=True)
                
                rollout_result = torch.matmul(cam, rollout_result)
            
            return rollout_result[0, 0, 1:]  # Remove CLS token, focus on patches
    
    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()


# Visualization Function
def visualize_attention(image, attention_rollout, patch_size=16, img_size=224):
    # Reshape attention to 2D
    n_patches = int(np.sqrt(attention_rollout.shape[0]))
    attention_map = attention_rollout.reshape(n_patches, n_patches).cpu().numpy()
    
    # Resize attention map to original image size
    attention_map = cv2.resize(attention_map, (img_size, img_size))
    
    # Normalize
    attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min())
    
    # Convert image
    if isinstance(image, torch.Tensor):
        image = image.squeeze(0).permute(1, 2, 0).cpu().numpy()
        image = (image - image.min()) / (image.max() - image.min())
    
    # Create heatmap
    heatmap = cv2.applyColorMap(np.uint8(255 * attention_map), cv2.COLORMAP_JET)
    heatmap = np.float32(heatmap) / 255
    
    # Superimpose
    superimposed = heatmap * 0.4 + image * 0.6
    
    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    axes[1].imshow(attention_map, cmap='hot')
    axes[1].set_title('Attention Map')
    axes[1].axis('off')
    
    axes[2].imshow(superimposed)
    axes[2].set_title('Superimposed')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return attention_map, superimposed

# Example Usage
if __name__ == "__main__":
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load CIFAR-10 dataset (example)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    
    val_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Initialize ViT model
    model = VisionTransformer(
        img_size=224,
        patch_size=16,
        n_classes=10,  # CIFAR-10 has 10 classes
        embed_dim=384,  # Smaller for demo
        depth=6,        # Smaller for demo
        n_heads=6,      # Smaller for demo
        drop_rate=0.1,
        attn_drop_rate=0.1
    ).to(device)
    
    
    # Explainability with Grad-Attention Rollout
    print("\nGenerating explanations...")
    
    # Get a sample image
    sample_image, sample_label = val_dataset[0]
    sample_image = sample_image.unsqueeze(0).to(device)
    
    # Initialize Grad-Attention Rollout
    rollout = GradAttentionRollout(model)
    
    # Generate attention rollout
    attention_rollout = rollout.rollout(sample_image, target_class=sample_label)
    
    # Visualize results
    original_image = sample_image.squeeze(0).cpu()
    attention_map, superimposed = visualize_attention(original_image, attention_rollout)
    
    # Cleanup hooks
    rollout.remove_hooks()
    
    # Plot training history
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    
    plt.subplot(1, 2, 2)
    plt.plot(val_accuracies)
    plt.title('Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    
    plt.tight_layout()
    plt.show()