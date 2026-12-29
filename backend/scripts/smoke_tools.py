# Manual script: makes live requests to the external tools.
import asyncio

from app.tools import google_trends, hacker_news, read_url, web_search


QUERY = "AI SaaS for Indian restaurants"


def print_evidence(items):
    for item in items:
        text = " ".join(item.snippet.split())[:100]
        print(f"{item.source} | {item.status} | {text}")


async def main():
    search_results = await web_search(QUERY)
    print_evidence(search_results)

    first_url = next(
        (
            item.url
            for item in search_results
            if item.status == "ok" and item.url
        ),
        None,
    )
    if first_url:
        print_evidence(await read_url(first_url))
    else:
        print("jina_reader | skipped | No successful search result URL.")

    print_evidence(await hacker_news(QUERY))
    print_evidence(await google_trends(QUERY, geo="IN"))


if __name__ == "__main__":
    asyncio.run(main())
