import urllib.request
import urllib.parse
from html.parser import HTMLParser

class DDGHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.results = []
        self.current_title = []
        self.current_snippet = []
        self.current_link = ""
        self.in_title = False
        self.in_snippet = False

    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        cls = attrs_dict.get("class", "")
        
        if tag == "a" and "result__url" in cls:
            self.in_title = True
            self.current_title = []
            self.current_link = attrs_dict.get("href", "")
        elif tag == "a" and "result__snippet" in cls:
            self.in_snippet = True
            self.current_snippet = []

    def handle_endtag(self, tag):
        if tag == "a" and self.in_title:
            self.in_title = False
        elif tag == "a" and self.in_snippet:
            self.in_snippet = False
            title_text = "".join(self.current_title).strip()
            snippet_text = "".join(self.current_snippet).strip()
            
            link = self.current_link
            if link.startswith("//duckduckgo.com/l/?uddg="):
                parsed = urllib.parse.urlparse("https:" + link if link.startswith("//") else link)
                qs = urllib.parse.parse_qs(parsed.query)
                if "uddg" in qs:
                    link = qs["uddg"][0]
            elif link.startswith("/l/?uddg="):
                parsed = urllib.parse.urlparse("https://duckduckgo.com" + link)
                qs = urllib.parse.parse_qs(parsed.query)
                if "uddg" in qs:
                    link = qs["uddg"][0]

            if title_text or snippet_text:
                self.results.append({
                    "title": title_text,
                    "snippet": snippet_text,
                    "link": link
                })

    def handle_data(self, data):
        if self.in_title:
            self.current_title.append(data)
        elif self.in_snippet:
            self.current_snippet.append(data)

def test():
    query = "FIFA World Cup 2026 predictions statistics favorites"
    safe_query = urllib.parse.quote(query)
    url = f"https://html.duckduckgo.com/html/?q={safe_query}"
    print(f"Fetching URL: {url}")
    
    req = urllib.request.Request(
        url, 
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            html = response.read().decode("utf-8", errors="ignore")
        print(f"HTML received. Length: {len(html)} characters.")
        
        # Save a chunk of HTML to verify structure if empty
        with open("scratch/ddg_raw.html", "w", encoding="utf-8") as f:
            f.write(html)
            
        parser = DDGHTMLParser()
        parser.feed(html)
        print(f"Parsed {len(parser.results)} results:")
        for idx, r in enumerate(parser.results[:5]):
            print(f"\nResult #{idx+1}:")
            print(f"  Title:   {r['title']}")
            print(f"  Snippet: {r['snippet']}")
            print(f"  Link:    {r['link']}")
    except Exception as e:
        print(f"Request failed: {e}")

if __name__ == "__main__":
    test()
