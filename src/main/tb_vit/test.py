# Corrected Grad-Attention Rollout Implementation
class GradAttentionRollout:
    def __init__(self, model):
        self.model = model
        self.attention_weights = []
        self.gradients = []
        self.hooks = []
    
    def save_attention_hook(self, module, input, output):
        """Save attention weights during forward pass"""
        if hasattr(module, 'attn_weights') and module.attn_weights is not None:
            # Save attention weights
            self.attention_weights.append(module.attn_weights.detach().clone())
            
            # Register hook on the attention weights tensor for gradients
            module.attn_weights.retain_grad()
            # We'll collect gradients after backward pass
    
    def save_gradient_hook(self, module, grad_input, grad_output):
        """Save gradients from attention modules"""
        # This hook captures gradients from the attention module output
        if len(self.gradients) < len(self.attention_weights):
            # We need to match gradients to attention weights
            pass
    
    def register_hooks(self):
        """Register forward hooks on attention layers"""
        # Clear any existing hooks
        self.remove_hooks()
        
        for name, module in self.model.named_modules():
            # Look for Attention modules
            if 'attn' in name.lower() and isinstance(module, nn.Module):
                # Register forward hook to capture attention weights
                hook = module.register_forward_hook(self.save_attention_hook)
                self.hooks.append(hook)
    
    def rollout(self, input_tensor, target_class=None, device='cuda'):
        """
        Compute Grad-Attention Rollout
        """
        # Clear previous data
        self.attention_weights = []
        self.gradients = []
        
        # Register hooks
        self.register_hooks()
        
        # Set model to eval but allow gradients
        self.model.eval()
        
        # Forward pass
        output = self.model(input_tensor)
        
        # Get target class
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        
        # Create one-hot encoding
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1.0
        
        # Compute gradients
        output.backward(gradient=one_hot, retain_graph=True)
        
        # Now collect gradients from attention weights
        for module_name, module in self.model.named_modules():
            if 'attn' in module_name.lower() and hasattr(module, 'attn_weights'):
                if module.attn_weights is not None and module.attn_weights.grad is not None:
                    self.gradients.append(module.attn_weights.grad.clone())
        
        # Compute rollout
        with torch.no_grad():
            if len(self.attention_weights) == 0:
                print("Warning: No attention weights collected")
                # Fallback: create dummy attention
                num_patches = (224 // 16) ** 2 + 1  # +1 for CLS token
                return torch.ones(num_patches - 1, device=device) / (num_patches - 1)
            
            # Initialize with identity matrix
            num_tokens = self.attention_weights[0].shape[-1]
            rollout_result = torch.eye(num_tokens, device=device)
            
            for i, attention in enumerate(self.attention_weights):
                # Get corresponding gradient if available
                grad_weight = 1.0
                if i < len(self.gradients):
                    # Use gradient magnitude as weight
                    grad_weight = self.gradients[i].abs().mean().item() + 1e-8
                
                # Average attention over heads
                attn_mean = attention.mean(dim=1)  # (B, N, N)
                
                # Apply gradient weighting
                attn_weighted = attn_mean * grad_weight
                
                # Clamp negative values and take first batch
                attn_weighted = attn_weighted.clamp(min=0)
                if attn_weighted.dim() == 3:
                    attn_weighted = attn_weighted[0]  # (N, N)
                
                # Add residual connection
                attn_weighted = attn_weighted + torch.eye(num_tokens, device=device)
                
                # Normalize
                attn_weighted = attn_weighted / attn_weighted.sum(dim=-1, keepdim=True)
                
                # Rollout: accumulate through layers
                rollout_result = torch.matmul(attn_weighted, rollout_result)
            
            # Get attention from CLS token (index 0) to patches
            # rollout_result[0] gives attention flow from CLS to all tokens
            cls_attention = rollout_result[0]
            
            # Return attention to patches only (exclude CLS token itself)
            return cls_attention[1:]
    
    def remove_hooks(self):
        """Remove all hooks"""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

# Alternative: Simplified version that works with our ViT
class ViTAttentionRollout:
    def __init__(self, model):
        self.model = model
    
    def rollout(self, input_tensor, target_class=None, method='grad', device='cuda'):
        """
        Compute attention rollout for ViT
        method: 'simple', 'grad', or 'rollout'
        """
        self.model.eval()
        
        # Store original attention
        original_attention_maps = []
        
        # Forward pass to get attention
        with torch.no_grad():
            output = self.model(input_tensor)
        
        # Check if model stores attention
        if not hasattr(self.model, 'attention_weights') or len(self.model.attention_weights) == 0:
            # Try to get attention from forward pass
            print("Model doesn't store attention weights, using fallback method")
            return self._fallback_rollout(input_tensor, device)
        
        attention_maps = self.model.attention_weights
        
        if method == 'simple':
            return self._simple_rollout(attention_maps, device)
        elif method == 'grad':
            return self._grad_rollout(input_tensor, attention_maps, target_class, device)
        elif method == 'rollout':
            return self._attention_rollout(attention_maps, device)
        else:
            raise ValueError(f"Unknown method: {method}")
    
   
    
    def _grad_rollout(self, input_tensor, attention_maps, target_class, device):
        """Gradient-weighted attention rollout"""
        # Need to recompute with gradients
        self.model.zero_grad()
        
        # Forward pass
        output = self.model(input_tensor)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass
        loss = output[0, target_class]
        loss.backward(retain_graph=True)
        
        with torch.no_grad():
            num_tokens = attention_maps[0].shape[-1]
            result = torch.eye(num_tokens, device=device)
            
            # Collect gradient information
            grad_magnitudes = []
            for name, param in self.model.named_parameters():
                if 'attn' in name and param.grad is not None:
                    grad_magnitudes.append(param.grad.abs().mean().item())
            
            if len(grad_magnitudes) == 0:
                grad_weights = [1.0] * len(attention_maps)
            else:
                # Normalize gradient weights
                grad_weights = torch.softmax(torch.tensor(grad_magnitudes), dim=0)
            
            for i, attn in enumerate(attention_maps):
                weight = grad_weights[i] if i < len(grad_weights) else 1.0
                
                attn_mean = attn.mean(dim=1).mean(dim=0)  # (N, N)
                attn_weighted = attn_mean * weight
                attn_weighted = attn_weighted.clamp(min=0)
                
                # Add residual
                attn_weighted = attn_weighted + torch.eye(num_tokens, device=device)
                attn_weighted = attn_weighted / attn_weighted.sum(dim=-1, keepdim=True)
                
                result = torch.matmul(attn_weighted, result)
            
            return result[0, 1:]
    
    
    
    