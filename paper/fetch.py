"""Download public inputs and verify their recorded SHA-256 hashes."""
from pathlib import Path
import hashlib, urllib.request
root=Path(__file__).resolve().parent/'test'
items={'model.safetensors': ('https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/resolve/main/model.safetensors',
                       '7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414'),
 'tiny.json': ('https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/resolve/main/config.json',
               '508e1f01aae55d73355cbdd82609be2f43ba5a0d3428837adbe56cf8391f8b39'),
 'vocab.txt': ('https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/resolve/main/vocab.txt',
               '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3'),
 'mini.safetensors': ('https://huggingface.co/gaunernst/bert-mini-uncased/resolve/main/model.safetensors',
                      'd07ef6c8ddf291b1f1444fe62e18b856a320d4f699876363b840713cb488438f'),
 'mini.json': ('https://huggingface.co/gaunernst/bert-mini-uncased/resolve/main/config.json',
               '6216e741e14a715237a4aa385eb7b95d675d8e0846b03aed1ee7696341ca27ea'),
 '11.txt': ('https://www.gutenberg.org/cache/epub/11/pg11.txt',
            '01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e'),
 '1342.txt': ('https://www.gutenberg.org/cache/epub/1342/pg1342.txt',
              'db9ada266958b1876bb95abedc2e9531813daafcb2ff9c6cf1218d1bfe856883'),
 '1661.txt': ('https://www.gutenberg.org/cache/epub/1661/pg1661.txt',
              '922e2a12ccb43a4c9544c260b2166c6ad2097aeb5957faeee113f173bb857cd0')}
def fetch():
    root.mkdir(exist_ok=True)
    for name,(url,digest) in items.items():
        path=root/name
        if path.exists():
            data=path.read_bytes()
        else:
            req=urllib.request.Request(url,headers={'User-Agent':'RoutingExperiment/1.0'})
            with urllib.request.urlopen(req,timeout=120) as stream:data=stream.read()
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError('Changed input or wrong file: '+name+' at '+url+'. See README.md.')
        if not path.exists():path.write_bytes(data)
        print('verified',name)
if __name__=='__main__':fetch()
