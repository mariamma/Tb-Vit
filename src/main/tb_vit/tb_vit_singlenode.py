import torch
from torch import nn
# from torchvision.models.vision_transformer import VisionTransformer
from vit_model.ViTmodel import VisionTransformer
from tb_dataloader import TBDataset
import wandb

import argparse
# import ssl
# ssl._create_default_https_context = ssl._create_unverified_context  # INSECURE! Use only for testing
from tqdm import tqdm
import os

import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from functools import partial


IMG_SIZE = 518
PATCH_SIZE = 14
columns = ['Normal', 'Tuberculosis']


def cleanup():
    dist.destroy_process_group()
    

    
def train(args, device):
    
    if not args.debug:
        wandb.init(project="tb_cxr", group=args.label, config=args, reinit=True)
        wandb.run.name = f"lr:{args.lr}_" + wandb.run.name
        runname = wandb.run.name
    else:
        runname = "debug"    
 
    # Load model on the correct GPU
    # torch.cuda.set_device(rank)
    model = VisionTransformer(img_size=IMG_SIZE, n_classes=len(columns),
        patch_size=PATCH_SIZE, embed_dim=768, depth=12, n_heads=12, mlp_ratio=4, qkv_bias=True,
        ).to(device)
    # model.default_cfg = default_cfgs['vit_base_patch14_518']
    print(model)
              
    # model = clean_load(model, args.checkpoint)
    # model = DDP(model, device_ids=[rank])  # Enable DDP
    
    # Use DistributedSampler for data parallelism
    train_data = TBDataset(columns=columns, split="train", img_size=(IMG_SIZE, IMG_SIZE))
    val_data = TBDataset(columns=columns, split="val", img_size=(IMG_SIZE, IMG_SIZE))

    train_sampler = torch.utils.data.distributed.DistributedSampler(train_data)
    val_sampler = torch.utils.data.distributed.DistributedSampler(val_data)

    train_loader = torch.utils.data.DataLoader(
        dataset=train_data,
        batch_size=args.train_batch_size,
        sampler=train_sampler,
        shuffle=False,
        pin_memory=False,
        num_workers=4,  # Increase (2-8 depending on CPU cores)
        persistent_workers=True  # Add this
    )
    val_loader = torch.utils.data.DataLoader(
        dataset=val_data,
        batch_size=args.val_batch_size,
        sampler=val_sampler,
        shuffle=False,
        pin_memory=False,
        num_workers=4,  # Increase (2-8 depending on CPU cores)
        persistent_workers=True  # Add this
    )

    criterion = nn.BCEWithLogitsLoss()
    
    optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay  # Critical for ViTs
        )
    main_lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs - args.lr_warmup_epochs, eta_min=args.lr_min
        )
    if args.lr_warmup_epochs > 0:
        if args.lr_warmup_method == "linear":
            warmup_lr_scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=args.lr_warmup_decay, total_iters=args.lr_warmup_epochs
            )
        lr_scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_lr_scheduler, main_lr_scheduler], milestones=[args.lr_warmup_epochs]
        )
    else:
        lr_scheduler = main_lr_scheduler
    

    best_acc = 0.0
    for epoch in tqdm(range(args.epoch_start, args.epoch_start + args.epochs)):
        epoch_stats = {}
        train_loss = 0
        train_iterations = 0
        val_loss = 0
        val_iterations = 0

        model.train()
        train_sampler.set_epoch(epoch)
        for images, labels in tqdm(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            if args.clip_grad_norm is not None:
                nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_norm)
            optimizer.step()
            train_loss += loss
            train_iterations += 1

        epoch_stats['train_loss'] = train_loss/train_iterations

        # Validation
        model.eval()
        correct = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss
                val_iterations += 1
                probs = torch.sigmoid(outputs)
                preds = (probs > 0.5).float()
                accuracy = (preds == labels).float().mean().item()
                correct += accuracy
        lr_scheduler.step()

        epoch_stats['val_loss'] = val_loss/val_iterations    

        val_acc = 100 * correct / val_iterations
        print(f'Epoch {epoch}, Val Acc: {100 * correct / val_iterations:.2f}%')
        epoch_stats['val_accuracy'] = val_acc


        if not args.debug:
            best_acc = val_acc
            torch.save({
                    "state_dict": model.state_dict(),
                    "config": {"img_size": IMG_SIZE, "epoch": epoch}  # Save config too
                }, os.path.join(args.model_folder, runname +"vits16_epoch"+ str(epoch) + ".pth"))
            wandb.log(epoch_stats, step=epoch)

    if not args.debug:            
        torch.save({
                    "state_dict": model.state_dict(),
                    "config": {"img_size": IMG_SIZE, "epoch": epoch}  # Save config too
                }, os.path.join(args.model_folder, runname +"vits16_last.pth"))
                
    cleanup()

    

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--lr', type=float, default=.003, help='Learning rate')
    parser.add_argument('--label', type=str, default="tb_cxr", help='Wandb label')
    parser.add_argument('--debug', action='store_true', help='Debug mode: disables wandb.')
    parser.add_argument('--n_runs', type=int, default=1, help='Number of experiment repetitions.')
    parser.add_argument('--epoch_start', type=int, default=0, help='Starting epoch.')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs.')
    parser.add_argument('--train_batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--val_batch_size', type=int, default=2, help='Batch size')
    parser.add_argument('--model_folder', type=str, default='/data8/rajiv/mariamma/checkpoints/vit_checkpoints/tb_vit14/', help='Model folder')
    parser.add_argument('--checkpoint', type=str, default='/data6/rajivporana_scratch/mariamma/cov_nih_vit/checkpoints/vits16_epoch1.pth', help='Model folder')
    parser.add_argument("--world_size", type=int, default=torch.cuda.device_count())

    parser.add_argument("--lr-warmup-epochs", default=3, type=int, help="the number of epochs to warmup (default: 0)")
    parser.add_argument("--lr-min", default=0.0, type=float, help="minimum lr of lr schedule (default: 0.0)")
    parser.add_argument("--clip-grad-norm", default=1, type=float, help="the maximum gradient norm (default None)")
    parser.add_argument(
        "--wd",
        "--weight-decay",
        default=.3,
        type=float,
        metavar="W",
        help="weight decay (default: 1e-4)",
        dest="weight_decay",
    )
    parser.add_argument("--lr-warmup-method", default="linear", type=str, help="the warmup method (default: constant)")
    parser.add_argument("--lr-warmup-decay", default=0.033, type=float, help="the decay for lr")
    args = parser.parse_args()

    train(args)

