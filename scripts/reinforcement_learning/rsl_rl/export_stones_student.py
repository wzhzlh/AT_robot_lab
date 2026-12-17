"""导出双输入梅花桩学生，检查 CPU TorchScript 与 ONNX 的数值一致性。"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import onnx
import onnxruntime as ort
import torch
import yaml


def export(checkpoint: Path):
    metadata = json.loads((checkpoint.parent / "student.json").read_text())
    out = checkpoint.parent / "exported" / checkpoint.stem
    out.mkdir(parents=True, exist_ok=True)
    model = torch.jit.load(str(checkpoint), map_location="cpu").eval()
    torch.manual_seed(0)
    names = ["history", "lidar_elevation"]
    width = metadata["history_dim"]
    shape = metadata["grid"]["local_shape_xy"]
    sample = (torch.randn(2, width), torch.zeros(2, 2, *shape))
    with torch.no_grad():
        torch.onnx.export(model, sample, str(out / "policy.onnx"), input_names=names, output_names=["actions"],
                          dynamic_axes={name: {0: "batch"} for name in names + ["actions"]},
                          opset_version=17, dynamo=False)
    onnx.checker.check_model(str(out / "policy.onnx"))
    session = ort.InferenceSession(str(out / "policy.onnx"), providers=["CPUExecutionProvider"])
    max_error = 0.
    for batch in (1, 8, 32):
        history = torch.randn(batch, width)
        grid = torch.zeros(batch, 2, *shape)
        if batch > 1:
            grid[:, 1] = (torch.rand(batch, *shape) < .3).float()
            grid[:, 0] = (-.5 + .3 * torch.rand(batch, *shape)) * grid[:, 1]
        with torch.no_grad():
            expected = model(history, grid).numpy()
        result = session.run(None, dict(zip(names, [history.numpy(), grid.numpy()])))[0]
        assert result.shape == (batch, metadata["actions"]) and np.isfinite(result).all()
        np.testing.assert_allclose(result, expected, rtol=1e-4, atol=1e-5)
        max_error = max(max_error, float(np.abs(result - expected).max()))
    shutil.copyfile(checkpoint, out / "policy.pt")
    # 学生不需要完整场地图或特权观测的切片信息。
    metadata["grid"] = {k: v for k, v in metadata["grid"].items()
                        if k.startswith(("local_", "mount_")) or k in (
                            "grid_hz", "scan_hz", "memory_s", "cell_size_m", "frame", "cell_sampling", "student_tensor"
                        )}
    teacher = Path(metadata["teacher"])
    config = teacher.parent / "params/env.yaml"
    if config.exists():
        # 轮足规划器内部顺序与策略输出顺序不同，按原训练动作配置还原。
        actions = yaml.load(config.read_text(), Loader=yaml.BaseLoader)["actions"]
        order = actions["joint_pos"]["joint_names"] + actions["joint_vel"]["joint_names"]
        if len(order) != metadata["actions"]:
            raise ValueError("输出宽度和控制器关节数量不一致")
        metadata["action_joint_order"] = order
    policy_meta = teacher.parent / "exported/policy_metadata.json"
    if metadata.get("terrain") == "gap" and metadata.get("requires_external_skill_switch") is False:
        policy_meta = Path(metadata["flat"]).parent / "exported/policy_metadata.json"
        metadata["history_actions"] = "previous_unscaled_student_outputs"
    if metadata.get("active_skill") == "forward_gap_0.36m":
        policy_meta = Path(metadata["flat"]).parent / "exported/policy_metadata.json"
        metadata["history_actions"] = "previous_unscaled_student_outputs"
        metadata["requires_external_skill_switch"] = True
        metadata["supports_stop_command"] = False
    if policy_meta.exists():
        layout = json.loads(policy_meta.read_text())
        if layout["num_actor_obs"] == width and layout["history_order"] == metadata["history_order"]:
            metadata["history_length"] = layout["history_length"]
            metadata["policy_terms_per_frame"] = layout["policy_terms"]
    if metadata.get("proprio_layout") in ("stones_motor_feedback_v1", "stones_direct_v1"):
        metadata["policy_terms_per_frame"] = [
            dict(name=name, start=a, stop=b, dim=b-a) for name, a, b in (
                ("command_progress_m", 0, 1), ("integrated_gyro_z_rad", 1, 2),
                ("base_ang_vel", 2, 5), ("projected_gravity", 5, 8), ("velocity_commands", 8, 11),
                ("joint_pos", 11, 27), ("joint_vel", 27, 43), ("actions", 43, 59))]
    if metadata.get("proprio_layout") == "stones_direct_v1":
        metadata["policy_terms_per_frame"][:2] = [dict(name="unused_zero", start=0, stop=2, dim=2)]
    metadata.update(checkpoint=checkpoint.name, sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    onnx_max_abs_error=max_error, output="actions", dtype="float32")
    (out / "policy_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(f"导出至 {out}，TorchScript 与 ONNX 最大绝对误差 {max_error:.6g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    export(parser.parse_args().checkpoint)
