# HUMoR: Hybrid UNETR with MoE inside UNETR : H U Moe R

## The Idea

What if we could make a model smarter by expanding it *horizontally* with a Mixture of Experts (MoE) architecture, and then use knowledge distillation to compress it back down? Turns out, it works pretty well!

The approach is simple:
1. **Expand**: Build a big chunky teacher model with MoE that has multiple expert networks working in parallel
2. **Distill**: Transfer that knowledge to a leaner student model
3. **Profit**: Get better performance with a model that's actually works a lot faster in inference and is light in size.

## Architecture

### Teacher Model: UNETR with MoE
![UNETR Teacher Architecture](diagrams/unetr.png)

Our teacher model uses a UNETR (UNet + Transformer) backbone enhanced with Mixture of Experts. Each transformer layer routes inputs to multiple specialized experts, allowing the model to learn different feature representations in parallel. Also added load balancing loss to prevent expert collapse.

### Student Model: Compact UNETR
![UNETR Student Architecture](diagrams/unetr_student.jpg)

The student model is a streamlined version without the MoE complexity. Through knowledge distillation, it learns to mimic the teacher's behavior while maintaining a much smaller footprint. It just has 2 encoder layers.

## Training Convergence

![Training Convergence](diagrams/humor_convergence_7.png)

The convergence plot shows our teacher model learning nicely over epochs, better than the original UNETR architecture. The MoE architecture helps it converge faster and achieve better performance compared to vanilla transformers.

## Key Features

- **Mixture of Experts (MoE)**: Horizontal model expansion with top-k expert routing
- **Load Balancing Loss**: Keeps all experts engaged and productive
- **Knowledge Distillation**: Transfers rich teacher knowledge to a compact student
- **Brain Tumor Segmentation**: Applied to medical image segmentation task to test it's effectiveness


## Results

The MoE teacher model achieves superior segmentation performance by leveraging multiple expert networks. The distilled student model maintains competitive accuracy while being significantly more efficient for deployment.

## Files

- `teachermodel.py` - UNETR with MoE architecture
- `studentmodel.py` - Compact UNETR for distillation
- `trainteacher.py` - Teacher training script
- `trainstudent.py` - Student training with distillation
- `distiller.py` - Knowledge distillation utilities
- `metrics.py` - Loss functions and evaluation metrics

## Why MoE + Distillation?

MoE lets us scale model capacity without the usual computational explosion (thanks to sparse routing). But MoE models can be tricky to deploy and larger in size. That's where distillation comes in, we get the best of both worlds: powerful teacher, practical student.

---
