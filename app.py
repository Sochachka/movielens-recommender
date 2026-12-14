"""Local, stateless MovieLens demo. Run evaluate.py before serving."""

import json

import numpy as np
from flask import Flask, jsonify, render_template, request

from ranking import Catalog, ROOT, load_data


def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 8192
    data, titles = load_data()
    report = json.loads((ROOT / "results" / "comparison.json").read_text(encoding="utf-8"))
    catalog = Catalog(data)
    weights = catalog.weights("ease", report["penalty"])
    names = titles.loc[catalog.items].tolist()
    sorted_ids = np.argsort(-catalog.popularity, kind="stable").tolist()

    @app.get("/")
    def home():
        return render_template("index.html")

    @app.post("/recommend")
    def recommend():
        body = request.get_json(silent=True)
        chosen = body.get("likes") if isinstance(body, dict) else None
        if (not isinstance(chosen, list) or len(chosen) > 20
                or any(type(i) is not int or i not in catalog.items for i in chosen)
                or len(set(chosen)) != len(chosen)):
            return jsonify(error="Укажите до 20 разных фильмов из каталога."), 400
        indices = catalog.items.get_indexer(chosen)
        profile = np.zeros((1, len(names)))
        profile[0, indices] = 5
        result = []
        for column in catalog.rank(profile, weights)[0]:
            reason = None
            if chosen:
                contributions = weights[indices, column]
                if contributions.max() > 0:
                    reason = names[indices[contributions.argmax()]]
            result.append({"title": names[column], "reason": reason, "id": int(catalog.items[column])})
        return jsonify(items=result)

    @app.get("/search")
    def search():
        query = request.args.get("q", "").strip().casefold()
        matches = [i for i in sorted_ids if query in names[i].casefold()]
        return jsonify([{"id": int(catalog.items[i]), "title": names[i]} for i in matches[:30]])

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5050)
