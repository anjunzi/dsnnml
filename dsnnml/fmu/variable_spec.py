# dsnnml/fmu/variable_spec.py
"""FMU 输入输出变量规范，对应 modelDescription.xml 中的 ModelVariables。"""

from __future__ import annotations
import typing as _typing

from dataclasses import dataclass


@dataclass
class FMUVariable:
    name: str
    unit: str
    description: str = ""
    dtype: str = "Float64"  # FMI 3.0 类型


@dataclass
class FMUVariableSpec:
    inputs: _typing.List[FMUVariable]
    outputs: _typing.List[FMUVariable]

    @classmethod
    def blackbox_standard(cls) -> FMUVariableSpec:
        """发动机黑匣 FMU 的标准变量规范（7输入 / 3输出）"""
        return cls(
            inputs=[
                FMUVariable("N1",      "rpm",   "低压转子转速"),
                FMUVariable("N2",      "rpm",   "高压转子转速"),
                FMUVariable("Wf",      "kg/s",  "燃油流量"),
                FMUVariable("P3",      "Pa",    "压气机出口总压"),
                FMUVariable("T3",      "K",     "压气机出口总温"),
                FMUVariable("P_inlet", "Pa",    "发动机进口总压"),
                FMUVariable("T_inlet", "K",     "发动机进口总温"),
            ],
            outputs=[
                FMUVariable("F",   "N",     "净推力"),
                FMUVariable("SFC", "kg/Ns", "单位耗油率"),
                FMUVariable("T4",  "K",     "涡轮前温度"),
            ],
        )
