import json
nb = json.load(open('pacman_rl_colab.ipynb', encoding='utf-8'))
cells = nb['cells']
print('Valid JSON - OK')
print('Total cells:', len(cells))
for i, c in enumerate(cells):
    preview = ''.join(c.get('source', []))[:70].replace('\n', ' ')
    print(f'  [{i+1:02d}] {c["cell_type"]:8} | {preview}')
