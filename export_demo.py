"""Build a private, local HTML demo using the same fitted item weights."""

import base64
import json

from ranking import Catalog, ROOT, load_data


def export():
    ratings, titles = load_data()
    model = Catalog(ratings)
    config = json.loads((ROOT / "results/comparison.json").read_text())
    weights = model.weights("ease", config["penalty"]).astype("<f4")
    values = json.dumps(titles.loc[model.items].tolist()).replace("<", "\\u003c")
    popularity = json.dumps(model.popularity.tolist())
    encoded = base64.b64encode(weights.tobytes()).decode()
    script = f"""
const names = {values};
const popularity = {popularity};
const weights = new Float32Array(Uint8Array.from(atob('{encoded}'), c => c.charCodeAt(0)).buffer);
"""
    script += """
const ids = names.map((_, i) => i);
const popular = [...ids].sort((a,b) => popularity[b] - popularity[a]);
async function localData(url, options) {
  if (url.startsWith('/search')) {
    const q = new URL(url, location.href).searchParams.get('q').trim().toLowerCase();
    const matches = popular.filter(i => names[i].toLowerCase().includes(q)).slice(0,30);
    return {ok:true, json:() => matches.map(i => ({id:i, title:names[i]}))};
  }
  const liked = JSON.parse(options.body).likes;
  const items = ids.filter(i => !liked.includes(i)).map(i => {
    let score = liked.length ? 0 : popularity[i];
    let best = 0;
    let reason = null;
    for (const id of liked) {
      const contribution = weights[id * names.length + i];
      score += contribution;
      if (contribution > best) {
        best = contribution;
        reason = names[id];
      }
    }
    return {id:i, title:names[i], reason, score};
  });
  items.sort((a,b) => b.score - a.score);
  return {ok:true, json:() => ({items:items.slice(0,10)})};
}
"""
    page = (ROOT / "templates/index.html").read_text(encoding="utf-8")
    page = page.replace("await fetch(", "await localData(").replace("<script>", "<script>" + script)
    (ROOT / "data/demo.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    export()
