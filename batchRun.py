import os
import dotenv
import multiprocessing
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from datetime import datetime, timezone

from supabase import create_client

from onDocumentUpload import run

dotenv.load_dotenv()


def _worker(doc):
    try:
        output = run(
            doc["id"],
            pdfpage_sust_start=doc["pdfpage_sust_start"],
            pdfpage_sust_end=doc["pdfpage_sust_end"],
        )
        return doc["id"], output, None
    except Exception as e:
        return doc["id"], None, str(e)


def batch_run(supabase, docs, max_workers=4):
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_worker, doc): doc["id"] for doc in docs}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing documents"):
            doc_id, output, error = future.result()
            if error:
                print(f"FAILED {doc_id}: {error}")
                continue
            supabase.table("document_transparency").upsert({
                "document_id": doc_id,
                "transparency": output,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }).execute()
            print(f"OK {doc_id}")


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn")

    supabase = create_client("https://gbixxtefgqebkaviusss.supabase.co", os.environ.get("SUPABASE_SECRET_KEY"))
    docs = pd.read_json("https://api.srnav.com/documents").to_dict("records")

    existing, page, page_size = set(), 0, 1000
    while True:
        rows = supabase.table("document_transparency").select("document_id").range(page * page_size, (page + 1) * page_size - 1).execute().data
        existing.update(r["document_id"] for r in rows)
        if len(rows) < page_size:
            break
        page += 1
    pending = [d for d in docs if d["id"] not in existing]
    print(f"{len(pending)} remaining / {len(docs)} total")

    batch_run(supabase, pending, max_workers=4)
