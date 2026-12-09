"""Build an offline review gallery for a scene directory.

Shows each original crop, generated scene, and Nutrition5k reference side by
side with Approve / Needs work / Drop controls and notes. Decisions stay in the
browser until you download ``review.json``; ``--apply-review`` copies them back
into ``config.json``.

Works on a prepared scene directory (``config.json``) or an extracted published
archive (``food_scene_eval_v1/manifest.json``)::

    uv run python -m synthetic_scenes.gallery data/food-scenes-v2
    uv run python -m synthetic_scenes.gallery data/food-scenes-v2 --apply-review review.json
"""

import argparse
import json
from pathlib import Path

from synthetic_scenes.scenes import CONFIG_NAME, load_config, save_config, scene_rows

TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Food scene review</title>
<style>
body{margin:0;font:14px/1.4 system-ui,sans-serif;background:#f6f7f4;color:#1c2d1b}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #dde2d8;padding:10px 20px;
display:flex;gap:12px;align-items:center;flex-wrap:wrap;z-index:1}
header h1{font-size:18px;margin:0 auto 0 0}button,select{font:inherit;padding:5px 10px;
border:1px solid #c9d0c3;border-radius:8px;background:#fff;cursor:pointer}
main{max-width:1400px;margin:auto;padding:16px 20px}
.scene{background:#fff;border:1px solid #dde2d8;border-radius:12px;padding:12px;margin-bottom:16px}
.row{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
figure{margin:0}img{width:100%;height:340px;object-fit:contain;background:#eef0ec;
border-radius:8px;cursor:zoom-in}figcaption{font-size:12px;color:#5b6957}
.meta{display:flex;gap:10px;align-items:center;margin:8px 0;flex-wrap:wrap}
.flag{background:#fff1d6;border-radius:6px;padding:1px 6px;font-size:12px}
textarea{flex:1;min-width:240px;min-height:34px;border:1px solid #c9d0c3;border-radius:8px;padding:6px}
details{font-size:12px;color:#5b6957}dialog{padding:0;border:0;background:#111}
dialog img{height:auto;max-height:92vh;max-width:95vw}
@media(max-width:850px){.row{grid-template-columns:1fr}}
</style></head><body>
<header><h1>Food scene review</h1><span id="stats"></span>
<select id="filter"><option value="all">All</option><option value="pending">Pending</option>
<option value="pass">Approved</option><option value="needs_work">Needs work</option>
<option value="drop">Drop</option></select>
<button id="prev">&larr;</button><span id="page"></span><button id="next">&rarr;</button>
<button id="export">Download review.json</button></header>
<main id="scenes"></main><dialog id="zoom"><img id="zoom_img" alt=""></dialog>
<script>
const DATA=__DATA__, KEY='food-scene-review:'+DATA.title, PAGE=12;
let reviews=JSON.parse(localStorage.getItem(KEY)||'{}'), page=0;
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const decision=s=>(reviews[s.id]||{}).decision||s.review_status||'pending';
function save(){localStorage.setItem(KEY,JSON.stringify(reviews));render()}
function fig(src,cap){return `<figure><img loading="lazy" src="${esc(src)}" alt="${esc(cap)}"><figcaption>${esc(cap)}</figcaption></figure>`}
function render(){
 const f=document.getElementById('filter').value;
 const shown=DATA.scenes.filter(s=>f==='all'||decision(s)===f);
 const pages=Math.max(1,Math.ceil(shown.length/PAGE));page=Math.min(page,pages-1);
 document.getElementById('page').textContent=`${page+1}/${pages}`;
 document.getElementById('stats').textContent=`${DATA.scenes.filter(s=>decision(s)==='pass').length}/${DATA.scenes.length} approved`;
 document.getElementById('scenes').innerHTML=shown.slice(page*PAGE,(page+1)*PAGE).map(s=>`<section class="scene">
 <div class="row">${fig(s.original_crop,'Original crop')}${fig(s.synthetic,'Generated scene')}${fig(s.source_item,'Nutrition5k '+s.nutrition5k_id+(s.reference_kcal!=null?' · '+Math.round(s.reference_kcal)+' kcal':''))}</div>
 <div class="meta"><strong>${esc(s.id)}</strong>${s.flags.map(x=>`<span class="flag">${esc(x)}</span>`).join('')}
 <select data-id="${esc(s.id)}">${['pending','pass','needs_work','drop'].map(d=>`<option value="${d}" ${decision(s)===d?'selected':''}>${d}</option>`).join('')}</select>
 <textarea data-note="${esc(s.id)}" placeholder="Food identity, portion, leftover original food, artifacts…">${esc((reviews[s.id]||{}).note)}</textarea></div>
 <details><summary>Prompt</summary>${esc(s.prompt)}</details></section>`).join('')||'<p>No scenes match.</p>';
}
document.addEventListener('change',e=>{const id=e.target.dataset.id;if(id){reviews[id]={...reviews[id],decision:e.target.value};save()}});
document.addEventListener('input',e=>{const id=e.target.dataset.note;if(id){reviews[id]={...reviews[id],note:e.target.value};localStorage.setItem(KEY,JSON.stringify(reviews))}});
document.addEventListener('click',e=>{if(e.target.matches('.scene img')){zoom_img.src=e.target.src;zoom.showModal()}else if(e.target.id==='zoom'||e.target.id==='zoom_img')zoom.close()});
document.getElementById('filter').onchange=()=>{page=0;render()};
document.getElementById('prev').onclick=()=>{page=Math.max(0,page-1);render();scrollTo(0,0)};
document.getElementById('next').onclick=()=>{page++;render();scrollTo(0,0)};
document.getElementById('export').onclick=()=>{const full={};for(const s of DATA.scenes)full[s.id]={...reviews[s.id],decision:decision(s)};
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({version:1,updated_at:new Date().toISOString(),reviews:full},null,2)],{type:'application/json'}));a.download='review.json';a.click()};
render();
</script></body></html>
"""


def find_config(scenes: Path) -> Path:
    for name in (CONFIG_NAME, "manifest.json"):
        if (scenes / name).exists():
            return scenes / name
    raise FileNotFoundError(f"No {CONFIG_NAME} or manifest.json in {scenes}")


def build(scenes: Path) -> Path:
    rows = scene_rows(load_config(find_config(scenes)))
    payload = json.dumps({"title": scenes.resolve().name, "scenes": rows})
    output = scenes / "gallery.html"
    output.write_text(TEMPLATE.replace("__DATA__", payload.replace("</", "<\\/")))
    return output


def apply_review(scenes: Path, review: Path) -> int:
    config_path = scenes / CONFIG_NAME
    config = load_config(config_path)
    decisions = json.loads(review.read_text())["reviews"]
    changed = 0
    for pair in config["pairs"]:
        entry = decisions.get(pair["id"])
        if entry:
            pair["review_status"] = entry.get("decision", "pending")
            if entry.get("note"):
                pair["review_note"] = entry["note"]
            changed += 1
    save_config(config_path, config)
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("scenes", type=Path, help="scene directory")
    parser.add_argument("--apply-review", type=Path, help="review.json to record")
    args = parser.parse_args()
    if args.apply_review:
        print(f"Recorded {apply_review(args.scenes, args.apply_review)} decisions")
    print(f"Open {build(args.scenes)}")


if __name__ == "__main__":
    main()
