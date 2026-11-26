
import hashlib
import json
from pathlib import Path

from pymilvus import MilvusClient
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from src.agent.vector_store import ScientificVectorStore


class MilvusCollection:
    """Milvus-backed collection using the existing embedding model."""

    def __init__(self, client, name):

        self.client = client
        self.name = name
        self.embed = DefaultEmbeddingFunction()

        if not client.has_collection(name):

            client.create_collection(
                collection_name=name,
                dimension=384,
                id_type="string",
                max_length=64,
                metric_type="COSINE",
                enable_dynamic_field=True
            )

    def count(self):

        stats = self.client.get_collection_stats(
            collection_name=self.name
        )

        return int(stats["row_count"])

    def upsert(self, ids, documents, metadatas):

        vectors = self.embed(documents)

        records = []

        for paper_id, document, metadata, vector in zip(
            ids, documents, metadatas, vectors
        ):

            records.append({
                "id": hashlib.sha256(
                    paper_id.encode("utf-8")
                ).hexdigest(),
                "paper_id": paper_id,
                "vector": [float(v) for v in vector],
                "document": document,
                "metadata_json": json.dumps(
                    metadata, ensure_ascii=False
                ),
                "peer_review_status": metadata[
                    "peer_review_status"
                ]
            })

        self.client.upsert(
            collection_name=self.name,
            data=records
        )

    def query(
        self,
        query_texts,
        n_results,
        where=None,
        include=None
    ):

        vectors = self.embed(query_texts)

        self.client.load_collection(collection_name=self.name)

        results = self.client.search(
            collection_name=self.name,
            data=[
                [float(v) for v in vector]
                for vector in vectors
            ],
            limit=n_results,
            filter="peer_review_status == 'verified'",
            output_fields=[
                "paper_id",
                "document",
                "metadata_json"
            ],
            search_params={
                "metric_type": "COSINE",
                "params": {}
            }
        )

        output = {
            "ids": [],
            "documents": [],
            "metadatas": [],
            "distances": []
        }

        for group in results:

            ids = []
            documents = []
            metadatas = []
            distances = []

            for hit in group:

                entity = hit["entity"]

                ids.append(entity["paper_id"])
                documents.append(entity["document"])

                metadatas.append(
                    json.loads(entity["metadata_json"])
                )

                distances.append(
                    1.0 - float(hit["distance"])
                )

            output["ids"].append(ids)
            output["documents"].append(documents)
            output["metadatas"].append(metadatas)
            output["distances"].append(distances)

        return output


class MilvusScientificVectorStore(ScientificVectorStore):
    """Persistent Milvus scientific evidence store."""

    def __init__(
        self,
        database_path="data/scientific_milvus.db",
        collection_name="scientific_papers",
        publication_verifier=None
    ):

        if not callable(
            getattr(publication_verifier, "verify", None)
        ):
            raise ValueError(
                "A publication verifier is required."
            )

        if (
            not isinstance(collection_name, str)
            or not collection_name.strip()
        ):
            raise ValueError("Invalid collection name.")

        self.publication_verifier = publication_verifier

        path = Path(database_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.client = MilvusClient(str(path))

        self.collection = MilvusCollection(
            self.client,
            collection_name.strip()
        )

    def close(self):
        self.client.close()
