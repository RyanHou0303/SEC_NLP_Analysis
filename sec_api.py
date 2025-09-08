import time,re,os,json,pathlib,typing as T
import requests
DEFAULT_HEADERS={
    "Accept":"application/json,text/plain,*/*",
    "Accept-Encoding": "gzip,deflate",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection":"keep-alive",
    "User-Agent": "houbohan0303@gmail.com",
}
class SECClient:
    def __init__(self,user_agent:str):
        if not user_agent or "@" not in user_agent:
            raise ValueError("SEC required a descriptive User-Agent with email")
        self.session = requests.Session()
        self.session.headers.update(DEFAULT_HEADERS|{"User-Agent": user_agent})
    def get_json(self,url:str,sleep:float = 0.2):
        r = self.session.get(url,timeout=30)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP{r.status_code}:{url[:200]}")
        time.sleep(sleep)
        return r.json()
    def get_text(self,url:str,sleep:float=0.2):
        r=self.session.get(url,timeout=30)
        if r.status_code!=200:
            raise RuntimeError(f"HTTP{r.status_code}:{url[:200]}")
        time.sleep(sleep)
        return r.text
    def download_to(self,url:str,path:str,sleep:float=0.2):
        os.makedirs(os.path.dirname(path),exist_ok=True)
        r = self.session.get(url,timeout = 60)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP{r.status_code}:{url[:200]}")
        with open(path,"wb") as f:
            f.write(r.content)
        time.sleep(sleep)
        return path
def normalize_ticker(t:str)->str:
    return t.strip().upper()
def cik_str(cik_int:int)->str:
    return f"{int(cik_int):010d}"