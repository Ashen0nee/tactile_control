#!/usr/bin/env python3
"""使用 Hydra 管理配置的 TacRoller 扩散策略训练入口示例。"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader


# === 1. 工具函数：日志、随机种子等 ==============================================

def setup_logging() -> Path:
    """使用 Hydra 默认输出目录初始化日志记录。"""
    output_dir = Path(HydraConfig.get().run.dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(output_dir / "train.log"),
        ],
    )
    return output_dir


def set_seed(seed: int) -> None:
    """设定随机种子，方便实验结果复现。"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# === 2. 组件构建：数据集 / 模型 / 优化器 ========================================

def build_dataset(cfg: DictConfig):
    """根据配置构建 TacRoller 数据集（此处为占位示例）。"""
    # 典型用法：解析 Hydra 配置，转换相对路径为绝对路径
    dataset_cfg: Dict[str, Any] = OmegaConf.to_container(cfg, resolve=True)  # type: ignore[assignment]
    if "root" in dataset_cfg:
        dataset_cfg["root"] = to_absolute_path(str(dataset_cfg["root"]))

    # 占位导入，提醒后续实现需要对应模块
    from tactile_control.datasets.tacroller import TacRollerDataset  # type: ignore

    return TacRollerDataset(dataset_cfg)


def build_dataloader(dataset, cfg: DictConfig) -> DataLoader:
    """构建 DataLoader，并根据配置启用多进程加载等特性。"""
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=cfg.get("shuffle", True),
        num_workers=cfg.get("num_workers", 4),
        pin_memory=True,
        drop_last=True,
    )


def build_model(cfg: DictConfig) -> torch.nn.Module:
    """根据模型配置实例化 TacRoller 扩散模型（占位示例）。"""
    from tactile_control.models.diffusion import TacRollerDiffusionModel  # type: ignore

    model_cfg: Dict[str, Any] = OmegaConf.to_container(cfg, resolve=True)  # type: ignore[assignment]
    model = TacRollerDiffusionModel(model_cfg)
    return model


def build_optimizer(model: torch.nn.Module, cfg: DictConfig) -> torch.optim.Optimizer:
    """选择并构建优化器，目前示例支持 AdamW。"""
    optim_type = cfg.type.lower()
    if optim_type == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=cfg.lr,
            betas=tuple(cfg.get("betas", (0.9, 0.999))),
            weight_decay=cfg.get("weight_decay", 0.0),
        )
    raise ValueError(f"未知优化器类型: {cfg.type}")


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: DictConfig | None):
    """根据需要创建学习率调度器。"""
    if cfg is None:
        return None
    sched_type = cfg.type.lower()
    if sched_type == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=cfg.t_max,
            eta_min=cfg.get("eta_min", 0.0),
        )
    raise ValueError(f"未知调度器类型: {cfg.type}")


# === 3. 训练循环 =================================================================

def train_loop(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    cfg: DictConfig,
    output_dir: Path,
    resume_ckpt: str | None,
) -> None:
    """核心训练逻辑，包含 AMP、断点续训与日志。"""
    logger = logging.getLogger("train")
    model.to(device)

    start_epoch = 0
    if resume_ckpt:
        checkpoint = torch.load(to_absolute_path(resume_ckpt), map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if scheduler and checkpoint.get("scheduler"):
            scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint.get("epoch", 0)
        logger.info("从 checkpoint %s 恢复，起始 epoch=%d", resume_ckpt, start_epoch)

    amp_enabled = cfg.get("amp", True)
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    num_epochs = cfg.epochs
    for epoch in range(start_epoch, num_epochs):
        model.train()
        running_loss = 0.0

        for step, batch in enumerate(dataloader):
            batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}

            with torch.cuda.amp.autocast(enabled=amp_enabled):
                loss_dict = model.forward_training(batch)
                loss = loss_dict["loss"]

            scaler.scale(loss).backward()

            grad_clip = cfg.get("grad_clip")
            if grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            running_loss += loss.item()
            if step % cfg.get("log_interval", 50) == 0:
                logger.info(
                    "[Epoch %d/%d][Step %d/%d] loss=%.4f",
                    epoch + 1,
                    num_epochs,
                    step,
                    len(dataloader),
                    loss.item(),
                )

        if scheduler:
            scheduler.step()

        if (epoch + 1) % cfg.get("ckpt_interval", 5) == 0:
            ckpt_path = output_dir / f"checkpoint_epoch_{epoch+1:04d}.pt"
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler else None,
                },
                ckpt_path,
            )
            logger.info("保存 checkpoint 到 %s", ckpt_path)

        avg_loss = running_loss / len(dataloader)
        logger.info("Epoch %d 完成，平均 loss=%.4f", epoch + 1, avg_loss)


# === 4. 主入口：Hydra 解析配置并启动训练 ==========================================


@hydra.main(version_base="1.3", config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    """Hydra 主函数：完成配置解析、组件构建与训练循环调用。"""
    output_dir = setup_logging()
    logging.getLogger(__name__).info("当前 Hydra 输出目录: %s", output_dir)

    set_seed(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    logging.getLogger(__name__).info("使用设备: %s", device)

    logging.getLogger(__name__).info("完整配置:\n%s", OmegaConf.to_yaml(cfg))

    dataset = build_dataset(cfg.data)
    dataloader = build_dataloader(dataset, cfg.train)

    model = build_model(cfg.model)
    optimizer = build_optimizer(model, cfg.optim)
    scheduler = build_scheduler(optimizer, cfg.get("scheduler"))

    resume_ckpt = cfg.get("resume")

    train_loop(
        model=model,
        dataloader=dataloader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        cfg=cfg.train,
        output_dir=output_dir,
        resume_ckpt=resume_ckpt,
    )


if __name__ == "__main__":
    main()
