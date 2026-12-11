"""sha256 of every file in the locked test and fresh folders, plus one digest per folder (sha256 of the sorted
"<sha256>  <relative path>" lines). Read-only. Writes data-sha256.txt and data-sha256.json next to this file."""
import hashlib, json, datetime
from pathlib import Path
ROOT = Path("C:/proj/halo-competition/halo-private-work/eval/data")
OUT = Path(__file__).resolve().parent
res, text = {}, []
for name, d in {"test": ROOT/"contracts/test", "fresh": ROOT/"contracts/fresh", "external": ROOT/"external"}.items():
    rows = sorted((p.relative_to(d).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest()) for p in d.rglob("*") if p.is_file())
    body = "".join(f"{h}  {p}\n" for p, h in rows)
    res[name] = {"files": len(rows), "folder_sha256": hashlib.sha256(body.encode()).hexdigest()}
    text.append(f"# {name}: {len(rows)} files, folder sha256 {res[name]['folder_sha256']}\n" + body)
res["recorded_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
(OUT/"data-sha256.txt").write_text("\n".join(text), newline="\n")
(OUT/"data-sha256.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
