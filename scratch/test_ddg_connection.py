import urllib.request
import urllib.parse

def test_headers(headers, label):
    query = "FIFA World Cup 2026 matches schedule news"
    safe_query = urllib.parse.quote(query)
    url = f"https://html.duckduckgo.com/html/?q={safe_query}"
    
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=6) as response:
            html = response.read().decode("utf-8", errors="ignore")
        print(f"[{label}] SUCCESS - HTML length: {len(html)}")
        return True
    except Exception as e:
        print(f"[{label}] FAILED - Error: {e}")
        return False

if __name__ == "__main__":
    print("Testing DuckDuckGo HTML search with different headers...")
    print("-" * 50)
    
    # 1. Simple User-Agent
    test_headers(
        {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"},
        "Simple UA"
    )
    
    # 2. Rich Browser-like headers
    rich_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:109.0) Gecko/20100101 Firefox/119.0",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Referer": "https://duckduckgo.com/",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1"
    }
    test_headers(rich_headers, "Rich Firefox Headers")
    
    # 3. Alternative DuckDuckGo Lite endpoint
    lite_url = "https://lite.duckduckgo.com/lite/"
    data = urllib.parse.urlencode({"q": "FIFA World Cup 2026 matches schedule news"}).encode("utf-8")
    req = urllib.request.Request(
        lite_url,
        data=data,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Content-Type": "application/x-www-form-urlencoded"
        }
    )
    try:
        with urllib.request.urlopen(req, timeout=6) as response:
            html = response.read().decode("utf-8", errors="ignore")
        print(f"[DDG Lite POST] SUCCESS - HTML length: {len(html)}")
    except Exception as e:
        print(f"[DDG Lite POST] FAILED - Error: {e}")
