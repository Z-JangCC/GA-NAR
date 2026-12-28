"""Download the three files needed to train on one physical system."""
import argparse
import hashlib
from pathlib import Path
import subprocess

REVISION = "465706af7e3812fd1b70b46e2bf3e34d1b025761"
SOURCE = f"https://raw.githubusercontent.com/Z-JangCC/GA-NAR/{REVISION}/ganar_reproducibility"
FILES = {
    "ieee118_acpf": {
        "data_store/processed/ieee118_acpf/dataset.npz": "c08c644b604c1de580ac1054d7fa143922b2ee0a30ab23223c70c7b39133be3c",
        "data_store/geometry/ieee118_acpf/geometry.npz": "4361713d2b55b467b5cf70296cb626344533dee8747c6ee847c98fc3db0825e2",
        "data_store/geometry/ieee118_acpf/geometry.json": "91dba64db6ca36c6860f9c27c2002a6e94dcd46704c2d76c3038390345fdde79"
    },
    "kuramoto64": {
        "data_store/processed/kuramoto64/dataset.npz": "027196c865144a6decef8a527d238339ef7ca9dc2aa5e33d6a0057f7767e6401",
        "data_store/geometry/kuramoto64/geometry.npz": "72a21036052d38b937f15e850437ac30ef7116a288aee44ad3ef172b872c41d4",
        "data_store/geometry/kuramoto64/geometry.json": "23fa220155c71124a6cee8bd5790cca797fed49664962fc72b47c609f2d72bc1"
    },
    "nonlinear_heat_fem": {
        "data_store/processed/nonlinear_heat_fem/dataset.npz": "0031cce5c4867e3ea45387d63059c9a1eecbbb445e1010f7d36d823f8732104c",
        "data_store/geometry/nonlinear_heat_fem/geometry.npz": "e2260272273dc421046d1bd33ff98e21700fb53b591b0f13f62b8d21c27c7806",
        "data_store/geometry/nonlinear_heat_fem/geometry.json": "ad9caabd437b89fab3d2b358a591b6f479479cdfa60a002360bc04abf84e1250"
    }
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system", choices=FILES)
    args = parser.parse_args()
    for filename, expected in FILES[args.system].items():
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name + ".part")
        if not path.exists():
            subprocess.run(["curl", "-fL", "--retry", "3", "--connect-timeout", "20", "-C", "-", f"{SOURCE}/{filename}", "-o", str(temp)], check=True)
        data = path if path.exists() else temp
        if hashlib.sha256(data.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {data}")
        if data == temp:
            temp.replace(path)
        print(f"Verified {path}")


if __name__ == "__main__":
    main()
