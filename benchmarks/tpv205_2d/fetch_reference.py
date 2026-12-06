"""Fetch Eric Dunham's public, unmodified FDMAP station tables from SCEC CVWS."""
import gzip
import html
from pathlib import Path
import re
from urllib.parse import urlencode
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
URL = 'https://strike.scec.org/cvws/cgi-bin/cvws.cgi'
STATIONS = [f'faultst{x}dp075' for x in ('-120','-075','-045','000','045','075','120')]
STATIONS += ['body030st-120dp075', 'body030st120dp075']


def fetch(user, spacing):
    dest = HERE / f'fdmap_{spacing}m'
    dest.mkdir(exist_ok=True)
    for station in STATIONS:
        fields = {'o':'1005', 'm':'tpv205-2d', 'mus':user, 'G1059'+station:'Raw Data'}
        with urlopen(URL, urlencode(fields).encode(), timeout=60) as response:
            page = response.read().decode()
        record = html.unescape(re.search(r'<pre>(.*?)</pre>', page, re.S | re.I)[1])
        assert station in page and 'code=FDMAP-2D' in record and f'element_size={spacing} m' in record
        (dest / (station+'.txt.gz')).write_bytes(gzip.compress(record.encode(), mtime=0))


if __name__ == '__main__':
    fetch('dunham3.2', 50)
    fetch('dunham3.4', 12.5)
