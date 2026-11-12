"""One fixed basis and explicitly numbered, independently pinned trajectories."""


def identification_ports(ports):
    names = list(ports)
    if len(names) != len(set(names)) or "basis" not in names:
        raise ValueError("辨识输入端口不得重复且必须含basis。")
    groups = {}
    for role in ("training", "evaluation"):
        count = sum(name.startswith(role + "_") for name in names)
        if not 1 <= count <= 128:
            raise ValueError("辨识训练/验收各要求1至128个独立输入端口。")
        groups[role] = [role + "_" + str(index) for index in range(count)]
    if set(names) != {"basis", *groups["training"], *groups["evaluation"]}:
        raise ValueError("辨识轨迹端口须从0连续编号，不接受未知或跳号输入。")
    return groups
