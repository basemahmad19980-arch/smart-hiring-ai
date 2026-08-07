import json

def create_chunks(normalized_json):

    data = json.loads(normalized_json)

    chunks = []

    for section,value in data.items():

        if not value:
            continue

        chunks.append({

            "section":section,

            "text":json.dumps(value)

        })

    return chunks