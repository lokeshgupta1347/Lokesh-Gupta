import app

q = "What are the standard office working hours?"

for use_hybrid in (False, True):
    app.USE_HYBRID = use_hybrid
    chunks, best = app.retrieve(q)
    print("=" * 60)
    print("hybrid" if use_hybrid else "vector only", "| best distance:", round(best, 3))
    for c in chunks:
        print(f"\n[dist {c['distance']:.2f}] page {c['page']}")
        print(c["text"])