import argparse
import torch.backends.cudnn as cudnn
import torch.optim
import torch.utils.data
import torchvision.datasets as datasets
from matplotlib import pyplot as plt, cm
from torchcam.methods import GradCAMpp
from torchvision.datasets import CIFAR10
from torchvision.transforms.functional import to_pil_image, to_tensor

from utils import *
import torchvision.transforms as transforms
import torch.nn.functional as F
from torch import nn
import time
import torchvision.utils
import numpy as np
from torch.utils.data import DataLoader
# from data.dataset import *
from optimizer.lars import LARS

import os

# import apex

parser = argparse.ArgumentParser(description='SDACL')
parser.add_argument('--experiment', type=str, default='cifar-attack2',
                    help='location for saving trained models')
parser.add_argument('--data', type=str, default='data/CIFAR10',
                    help='location of the data')
parser.add_argument('--dataset', type=str, default='cifar10',
                    help='which dataset to be used, (cifar10 or cifar100)')

parser.add_argument('--batch_size', type=int, default=512, help='batch size')
parser.add_argument('--epochs', default=1000, type=int,
                    help='number of total epochs to run')

parser.add_argument('--print_freq', default=10,
                    type=int, help='print frequency')

parser.add_argument('--checkpoint', default='', type=str,
                    help='saving pretrained model')
parser.add_argument('--resume', action='store_true', help='if resume training')

parser.add_argument('--optimizer', default='lars',
                    type=str, help='optimizer type')
parser.add_argument('--lr', default=5.0, type=float, help='optimizer lr')
parser.add_argument('--scheduler', default='cosine',
                    type=str, help='lr scheduler type')

parser.add_argument('--swap_param', type=float,
                    default=2 / 3, help='weight swap param')

parser.add_argument('--twoLayerProj', action='store_true',
                    help='if specified, use two layers linear head for simclr proj head')
parser.add_argument('--pgd_iter', default=5, type=int,
                    help='how many iterations employed to attack the model')

parser.add_argument('--gpu_id', type=str, default='0')
parser.add_argument('--val_frequency', type=int, default=10, help='test performance frequency')
parser.add_argument('--reload_frequency', type=int, default=50, help='data reload frequency')

args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_id
n_gpu = torch.cuda.device_count()
device = 'cuda'

# 根据阈值生成掩码图
def create_threshold_mask_batch(heatmaps_batch: torch.Tensor, means_vector: torch.Tensor,
                                offset: float = 0.0) -> np.ndarray:
    thresholds_batch = means_vector + offset
    thresholds_reshaped = thresholds_batch[:, None, None]
    binary_mask_tensor = heatmaps_batch > thresholds_reshaped
    binary_mask_np_batch = binary_mask_tensor.cpu().numpy().astype(np.uint8)
    return binary_mask_np_batch

# 将(4,4)的热图转换为(32,32)
def overlay_mask_batch(
        imgs_batch: torch.Tensor,
        masks_batch: torch.Tensor,
        colormap: str = "jet",
        alpha: float = 0.7
) -> torch.Tensor:
    if not isinstance(imgs_batch, torch.Tensor) or not isinstance(masks_batch, torch.Tensor):
        raise TypeError("图像和掩码参数必须是 torch.Tensor")
    if not isinstance(alpha, float) or alpha < 0 or alpha >= 1:
        raise ValueError("alpha 参数应为 0 到 1 之间的浮点数")

    device = imgs_batch.device
    cmap = cm.get_cmap(colormap)
    masks_resized = F.interpolate(
        masks_batch.unsqueeze(1),
        size=(imgs_batch.shape[2], imgs_batch.shape[3]),
        mode='bicubic',
        align_corners=False
    ).squeeze(1)

    masks_np = masks_resized.cpu().numpy()
    overlay_np = (255 * cmap(masks_np ** 2)[:, :, :, :3]).astype(np.uint8)
    overlay_tensor = torch.from_numpy(overlay_np).permute(0, 3, 1, 2).to(device)
    imgs_batch_255 = (imgs_batch * 255).byte()
    overlayed_imgs = (alpha * imgs_batch_255 + (1 - alpha) * overlay_tensor).byte()
    return overlayed_imgs

# ======================= START: CODE MODIFICATION =======================
# 创建批量处理裁剪区域 (已修改以支持动态课程学习)
class BatchConstrainedCropper:
    def __init__(self, size, ratio=(3.0 / 4.0, 4.0 / 3.0),
                 max_attempts=10, min_mask_coverage=0.5):
        """
        修改: 移除了固定的 scale 参数。
        scale 将在 __call__ 方法中根据当前的 strength 动态计算。
        """
        self.size = size
        self.ratio = ratio
        self.max_attempts = max_attempts
        self.min_mask_coverage = min_mask_coverage
        # 这个生成器仍然有用，因为 get_params 方法允许我们覆盖 scale 和 ratio
        self.cropper_params_generator = transforms.RandomResizedCrop(size=self.size)

    def __call__(self, imgs_batch: torch.Tensor, masks_batch_np: np.ndarray, strength: float) -> torch.Tensor:
        """
        修改: 新增 strength 参数来动态调整裁剪的 scale。
        """
        cropped_images_list = []
        # 核心: 根据 strength 动态计算裁剪的 scale 范围
        dynamic_scale = (1.0 - 0.9 * strength, 1.0)

        for i in range(imgs_batch.size(0)):
            img_tensor = imgs_batch[i]
            mask_np = masks_batch_np[i]
            img_pil = to_pil_image(img_tensor)
            total_mask_pixels = np.sum(mask_np)
            found_crop = False

            if total_mask_pixels > 0:
                for _ in range(self.max_attempts):
                    # 使用动态计算出的 dynamic_scale
                    top, left, h, w = self.cropper_params_generator.get_params(img_pil, dynamic_scale, self.ratio)
                    mask_crop = mask_np[top: top + h, left: left + w]
                    retained_mask_pixels = np.sum(mask_crop)
                    if retained_mask_pixels / total_mask_pixels >= self.min_mask_coverage:
                        cropped_pil = transforms.functional.resized_crop(img_pil, top, left, h, w, list(self.size))
                        found_crop = True
                        break

            if not found_crop:
                cropped_pil = transforms.functional.center_crop(img_pil, list(self.size))

            cropped_images_list.append(to_tensor(cropped_pil))

        return torch.stack(cropped_images_list).to(imgs_batch.device)
# ======================= END: CODE MODIFICATION =======================

def main():
    global args

    assert args.dataset in ['cifar100', 'cifar10', 'stl10']

    save_dir = os.path.join('checkpoints', args.experiment)
    if os.path.exists(save_dir) is not True:
        os.system("mkdir -p {}".format(save_dir))

    log = logger(path=save_dir)
    log.info(str(args))

    bn_names = ['normal', 'pgd']

    # define model
    if args.dataset != 'stl10':
        from models.resnet_multi_bn import resnet18_momentum, proj_head
    else:
        from models.resnet_multi_bn_stl import resnet18_momentum, proj_head
    model = resnet18_momentum(pretrained=False, bn_names=bn_names)

    ch = model.encoder_k.fc.in_features
    model.encoder_q.fc = proj_head(ch, bn_names=bn_names, twoLayerProj=args.twoLayerProj)
    model.encoder_k.fc = proj_head(ch, bn_names=bn_names, twoLayerProj=args.twoLayerProj)
    model._init_encoder_k()
    model.cuda()
    cudnn.benchmark = True

    tfs_train_initial = transforms.Compose([
        transforms.ToTensor(),
    ])
    tfs_val = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    tfs_test = transforms.Compose([
        transforms.ToTensor(),
    ])

    # dataset process
    if args.dataset == 'cifar10':
        # 使用标准的 torchvision.datasets.CIFAR10
        train_datasets = datasets.CIFAR10(
            root=args.data, train=True, transform=tfs_train_initial, download=True)
        val_train_datasets = datasets.CIFAR10(
            root=args.data, train=True, transform=tfs_val, download=True)
        test_datasets = datasets.CIFAR10(
            root=args.data, train=False, transform=tfs_test, download=True)
        num_classes = 10
    elif args.dataset == 'cifar100':
        # 同样，如果使用cifar100，也应该用标准版本
        train_datasets = datasets.CIFAR100(
            root=args.data, train=True, transform=tfs_train_initial, download=True)
        val_train_datasets = datasets.CIFAR100(
            root=args.data, train=True, transform=tfs_val, download=True)
        test_datasets = datasets.CIFAR100(
            root=args.data, train=False, transform=tfs_test, download=True)
        num_classes = 100

    else:
        print("unknown dataset")
        assert False

    train_loader = torch.utils.data.DataLoader(
        train_datasets,
        num_workers=4,
        batch_size=args.batch_size,
        shuffle=True)

    val_train_loader = torch.utils.data.DataLoader(
        val_train_datasets,
        num_workers=4,
        batch_size=args.batch_size,
        shuffle=True)

    test_loader = torch.utils.data.DataLoader(
        test_datasets,
        num_workers=4,
        batch_size=args.batch_size)

    if args.optimizer == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    elif args.optimizer == 'lars':
        optimizer = LARS(model.parameters(), lr=args.lr, weight_decay=1e-6)
    elif args.optimizer == 'sgd':
        optimizer = torch.optim.SGD(
            model.parameters(), lr=args.lr, weight_decay=1e-4, momentum=0.9)
    else:
        print("no defined optimizer")
        assert False

    if args.scheduler == 'constant':
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[], gamma=0.1)
    elif args.scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step: cosine_annealing(step,
                                                    args.epochs,
                                                    1,  # since lr_lambda computes multiplicative factor
                                                    1e-6 / args.lr,
                                                    warmup_steps=10)
        )
    else:
        print("unknown schduler: {}".format(args.scheduler))
        assert False

    start_epoch = 1
    if args.checkpoint != '':
        checkpoint = torch.load(args.checkpoint)
        if 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)

    if args.resume:
        if args.checkpoint == '':
            checkpoint = torch.load(os.path.join(save_dir, 'model.pt'))
            if 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'])
            else:
                model.load_state_dict(checkpoint)

        if 'epoch' in checkpoint and 'optim' in checkpoint:
            start_epoch = checkpoint['epoch'] + 1
            optimizer.load_state_dict(checkpoint['optim'])
            for i in range(start_epoch - 1):
                scheduler.step()
            log.info("resume the checkpoint {} from epoch {}".format(
                args.checkpoint, checkpoint['epoch']))
        else:
            log.info("cannot resume since lack of files")
            assert False

    for epoch in range(start_epoch, args.epochs + 1):

        log.info("current lr is {}".format(
            optimizer.state_dict()['param_groups'][0]['lr']))
        strength = 1.0  # 默认值
        post_crop_transforms = None  # 默认值
        # reload the dataset
        if (epoch % args.reload_frequency == 1 or args.resume or args.reload_frequency == 1):
            args.resume = False
            strength = 1 - (epoch - 1) / args.epochs
            post_crop_transforms = reload(strength)
            log.info("<== Data reloaded ==>")

        log.info("current strength is {}".format(strength))
        train(train_loader, model, optimizer, scheduler,
              epoch, log, num_classes=num_classes, post_crop_transforms=post_crop_transforms)

        if (epoch % 25 == 0):
            save_checkpoint({
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'optim': optimizer.state_dict(),
            }, filename=os.path.join(save_dir, 'model.pt'))

            save_checkpoint({
                'epoch': epoch,
                'state_dict': model.encoder_k.state_dict(),
            }, filename=os.path.join(save_dir, 'model_encoder_k.pt'))

        if epoch % args.val_frequency == 0:
            acc, tacc, rtacc = validate(val_train_loader, test_loader,
                                        model, log, num_classes=num_classes)
            log.info('train_accuracy {acc:.3f}'
                     .format(acc=acc))
            log.info('test_accuracy {tacc:.3f}'
                     .format(tacc=tacc))
            log.info('test_robust_accuracy {rtacc:.3f}'
                     .format(rtacc=rtacc))

            # evaluate acc
            save_checkpoint({
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'optim': optimizer.state_dict(),
                'acc': acc,
                'tacc': tacc,
                'rtacc': rtacc,
            }, filename=os.path.join(save_dir, 'model_{}.pt'.format(epoch)))

            save_checkpoint({
                'epoch': epoch,
                'state_dict': model.state_dict(),
            }, filename=os.path.join(save_dir, 'model_encoder_k_{}.pt'.format(epoch)))


# --- START: 新增的 GradCAMpp 定制类 ---
from functools import partial


class GradCAMppForMultiBN(GradCAMpp):
    """
    GradCAMpp 的一个定制版本，专门用于处理输出为 [Tensor, str] 列表的 resnet_multi_bn 模型。
    """

    def _hook_a(self, module, input, output, idx=0):
        feature_map = output[0]
        self.hook_a[idx] = feature_map.data

    def _hook_g(self, module, input, output, idx=0):
        feature_map = output[0]
        if self._hooks_enabled:
            self.hook_handles.append(feature_map.register_hook(partial(self._store_grad, idx=idx)))


def train(train_loader, model, optimizer, scheduler, epoch, log, num_classes, post_crop_transforms):
    losses = AverageMeter()
    losses.reset()
    data_time_meter = AverageMeter()
    train_time_meter = AverageMeter()
    end = time.time()

    # 实例化约束性裁剪器
    constrained_cropper = BatchConstrainedCropper(
        size=(32, 32),
        min_mask_coverage=0.5,
        max_attempts=20
    )

    # =================================================================================
    # --- 【新增核心部分】定义“裁剪后”的批量数据增强流程 ---
    # =================================================================================
    # 这些变换可以直接作用于 (B, C, H, W) 的张量批次
    # 计算当前 epoch 对应的动态强度
    strength = 1 - (epoch - 1) / args.epochs
    if post_crop_transforms is None:
        post_crop_transforms = reload(strength)  # 使用当前 strength 创建默认变换
    # 【核心修复 1】: 将钩子放在有梯度的 encoder_q 上

    cam_extractor = GradCAMppForMultiBN(model, 'encoder_q.layer4')

    for i, (inputs, targets) in enumerate(train_loader):

        original_batch = inputs.to(device)
        out = model.encoder_q(original_batch, bn_name='normal')

        target_classes_batch = out.argmax(dim=1)
        # 生成热图(4,4)
        activation_maps_batch_small = cam_extractor(target_classes_batch.tolist(), out)[0].squeeze(1)
        activation_maps_batch = F.interpolate(
            activation_maps_batch_small.unsqueeze(1),
            size=(32, 32), mode='bicubic', align_corners=False).squeeze(1)

        overlayed_batch = overlay_mask_batch(original_batch, activation_maps_batch_small)
        # 计算所有的阈值
        mean_values_vector = torch.mean(activation_maps_batch, dim=(1, 2))
        # 生成掩码图
        binary_mask_batch_np = create_threshold_mask_batch(
            activation_maps_batch, mean_values_vector, offset=0.0)

        # 步骤1: 生成第一个约束性裁剪
        constrained_cropped_batch_1 = constrained_cropper(original_batch, binary_mask_batch_np, strength)

        view1 = post_crop_transforms(constrained_cropped_batch_1)
        # --- 步骤2: 生成 View 2  ---

        constrained_cropped_batch_2 = constrained_cropper(original_batch, binary_mask_batch_np, strength)

        view2 = post_crop_transforms(constrained_cropped_batch_2)

        # --- 核心操作: 使用 torch.stack 合并两个视图 ---
        combined_inputs = torch.stack([view1, view2], dim=1)

        data_time = time.time() - end
        data_time_meter.update(data_time)

        d = combined_inputs.size()
        # print("inputs origin shape is {}".format(d))
        inputs = combined_inputs.reshape(d[0] * 2, d[2], d[3], d[4]).cuda()
        inputs_adv = PGD_contrastive(model, inputs, iters=args.pgd_iter)
        features_adv = model.train()(inputs_adv, 'pgd', swap=True)
        features = model.train()(inputs, 'normal', swap=True)
        model._momentum_update_encoder_k()

        weight_adv = min(
            1.0 + (epoch // args.reload_frequency) * (args.reload_frequency / args.epochs) * args.swap_param, 2)

        loss = (nt_xent(features) * (2 - weight_adv) +
                nt_xent(features_adv) * weight_adv) / 2

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.update(float(loss.detach().cpu()), inputs.shape[0])

        train_time = time.time() - end
        end = time.time()
        train_time_meter.update(train_time)

        # torch.cuda.empty_cache()
        if i % args.print_freq == 0:
            log.info('Epoch: [{0}][{1}/{2}]\t'
                     'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                     'data_time: {data_time.val:.2f}\t'
                     'iter_train_time: {train_time.avg:.2f}\t'.format(
                epoch, i, len(train_loader), loss=losses,
                data_time=data_time_meter, train_time=train_time_meter))
    scheduler.step()
    return losses.avg


def validate(val_loader, test_loader, model, log, num_classes=10):
    """
    Run evaluation
    """
    criterion = nn.CrossEntropyLoss()
    criterion = criterion.cuda()

    train_time_meter = AverageMeter()
    losses = AverageMeter()
    losses.reset()
    end = time.time()

    # train a fc on the representation
    # Note that the backbone of model.encoder_k never needs gradient

    previous_fc = model.encoder_k.fc
    ch = model.encoder_k.fc.in_features
    model.encoder_k.fc = nn.Linear(ch, num_classes)
    model.cuda()

    epochs_max = 25
    lr = 0.01

    parameters = list(filter(lambda p: p.requires_grad, model.encoder_k.parameters()))
    assert (len(parameters) == 2)

    optimizer = torch.optim.SGD(
        parameters, lr=lr, weight_decay=2e-4, momentum=0.9, nesterov=True)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[10, 20], gamma=0.1)

    for epoch in range(epochs_max):
        log.info("current lr is {}".format(
            optimizer.state_dict()['param_groups'][0]['lr']))

        for i, (sample) in enumerate(val_loader):
            x, y = sample[0].cuda(), sample[1].cuda()
            p = model.eval()(x, 'pgd')

            loss = criterion(p, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.update(float(loss.detach().cpu()))

            train_time = time.time() - end
            end = time.time()
            train_time_meter.update(train_time)

        scheduler.step()

        log.info('Test epoch: ({0})\t'
                 'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                 'train_time: {train_time.avg:.2f}\t'.format(
            epoch, loss=losses, train_time=train_time_meter))

    acc = []
    round = 0
    for loader in [val_loader, test_loader, test_loader]:
        round += 1
        losses = AverageMeter()
        losses.reset()
        top1 = AverageMeter()

        for i, (inputs, targets) in enumerate(loader):
            inputs = inputs.cuda()
            targets = targets.cuda()
            if round == 3:
                inputs = pgd_attack(model, inputs, targets, device,
                                    eps=8.0 / 255, alpha=2.0 / 255, iters=20, advFlag='pgd').data

            for name, param in model.encoder_k.named_parameters():
                if name not in ['fc.weight', 'fc.bias']:
                    param.requires_grad = False
            parameters = list(
                filter(lambda p: p.requires_grad, model.encoder_k.parameters()))
            assert len(parameters) == 2  # fc.weight, fc.bias
            # compute output
            with torch.no_grad():
                outputs = model.eval()(inputs, 'pgd')
                loss = criterion(outputs, targets)

            outputs = outputs.float()
            loss = loss.float()

            # measure accuracy and record loss
            prec1 = accuracy(outputs.data, targets)[0]
            losses.update(loss.item(), inputs.size(0))
            top1.update(prec1.item(), inputs.size(0))

            if i % args.print_freq == 0:
                log.info('Test: [{0}/{1}]\t'
                         'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                         'Accuracy {top1.val:.3f} ({top1.avg:.3f})'.format(
                    i, len(loader), loss=losses, top1=top1))

        acc.append(top1.avg)

    # recover every thing
    model.encoder_k.fc = previous_fc
    model.cuda()

    for param in model.encoder_k.parameters():
        param.requires_grad = False

    return acc


def save_checkpoint(state, filename='weight.pt'):
    """
    Save the training model
    """
    torch.save(state, filename)


def PGD_contrastive(model, inputs, eps=8. / 255., alpha=2. / 255., iters=10):
    """
    带有加权掩码的PGD对抗攻击，用于对比学习。
    攻击将重点集中在由GradCAM++识别出的模型关注区域，同时对背景区域施加较弱的攻击。
    """
    # =================================================================================
    # --- Part 1: 生成用于指导攻击的掩码 ---
    # =================================================================================

    # 1. 初始化 GradCAMpp
    cam_extractor = GradCAMppForMultiBN(model, 'encoder_q.layer4')

    # 2. 从干净输入生成掩码

    out = model.encoder_q(inputs, bn_name='pgd')
    target_classes_batch = out.argmax(dim=1)
    activation_maps_batch_small = cam_extractor(target_classes_batch.tolist(), out)[0].squeeze(1)
    activation_maps_batch = F.interpolate(
        activation_maps_batch_small.unsqueeze(1),
        size=(inputs.shape[2], inputs.shape[3]),
        mode='bicubic',
        align_corners=False
    ).squeeze(1)
    mean_values_vector = torch.mean(activation_maps_batch, dim=(1, 2))
    binary_mask_batch_np = create_threshold_mask_batch(
        activation_maps_batch, mean_values_vector, offset=0.0)
    # 将Numpy掩码转为Torch张量，值为0.0或1.0
    binary_mask_tensor = torch.from_numpy(binary_mask_batch_np).to(inputs.device).float().unsqueeze(1)

    # 3. 释放CAM提取器钩子
    cam_extractor.remove_hooks()

    # =================================================================================
    # --- 【核心修改】 Part 2: 创建加权掩码 ---
    # =================================================================================
    # 定义重点区域和背景区域的攻击权重
    foreground_weight = 1.0  # 重点区域权重
    background_weight = 0.2  # 背景区域权重，这是一个超参数，可以调整

    # 利用二值化掩码生成加权掩码
    # 背景区域 (binary_mask_tensor=0) 的权重为 background_weight
    # 重点区域 (binary_mask_tensor=1) 的权重为 background_weight + (1.0 - 0.2) * 1.0 = 1.0
    weighted_mask = background_weight + (foreground_weight - background_weight) * binary_mask_tensor


    # =================================================================================
    # --- Part 3: 执行带有加权掩码的 PGD 迭代攻击 ---
    # =================================================================================

    # 初始化随机扰动
    delta = torch.rand_like(inputs) * eps * 2 - eps
    delta = torch.nn.Parameter(delta)

    for _ in range(iters):
        features = model.eval()(inputs + delta, 'pgd', swap=True)

        model.zero_grad()
        loss = nt_xent(features)
        loss.backward()

        # --- 【核心修改】更新步骤: 将梯度与【加权掩码】相乘 ---
        # 这样，重点区域的梯度被乘以1.0，背景区域的梯度被乘以0.2
        update_step = alpha * delta.grad.sign() * weighted_mask
        delta.data = delta.data + update_step
        # --- ------------------------------------ ---

        delta.grad = None
        # 裁剪扰动范围
        delta.data = torch.clamp(delta.data, min=-eps, max=eps)
        # 裁剪图像像素值范围
        delta.data = torch.clamp(inputs + delta.data, min=0, max=1) - inputs

    return (inputs + delta).detach()

def reload(strength):
    """
    根据给定的强度，生成一个动态的数据增强变换流程。
    这个函数不再创建和返回 DataLoader。

    Args:
        strength (float): 当前的数据增强强度 (从 1.0 衰减到 0.0)。
        dataset_name (str): 数据集名称 ('cifar10', 'stl10', etc.)。

    Returns:
        transforms.Compose: 根据强度调整过的数据增强变换对象。
    """
    # 根据强度调整颜色抖动
    rnd_color_jitter = transforms.RandomApply([transforms.ColorJitter(
        0.4 * strength, 0.4 * strength, 0.4 * strength, 0.1 * strength)], p=0.8)

    # 根据强度调整灰度化概率
    rnd_gray = transforms.RandomGrayscale(p=0.2 * strength)

    # 裁剪操作是必须的，但我们可以让它的随机性降低
    # 这里我们不直接在 post_crop_transforms 中加入 RandomResizedCrop
    # 因为约束性裁剪 BatchConstrainedCropper 内部已经实现了这个逻辑
    # 我们可以在 BatchConstrainedCropper 的 scale 上应用 strength，但这会增加复杂性
    # 目前，我们只在色彩和翻转上应用强度衰减

    post_crop_transforms = transforms.Compose([
        # 水平翻转的概率可以保持不变，因为它不引入失真
        transforms.RandomHorizontalFlip(p=0.5),
        rnd_color_jitter,
        rnd_gray,
        # 注意：这里不需要 ToTensor()，因为输入已经是张量了
    ])

    return post_crop_transforms



if __name__ == '__main__':
    main()
