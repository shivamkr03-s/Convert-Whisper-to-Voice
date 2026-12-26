from pathlib import Path
import re
root=Path(__file__).resolve().parents[1]
dist=root/'frontend/preview'
html=(dist/'index.html').read_text(encoding='utf8')
js=next((dist/'assets').glob('*.js')).read_text(encoding='utf8')
css=next((dist/'assets').glob('*.css')).read_text(encoding='utf8')
html=re.sub('<script[^>]*></script>','',html)
html=re.sub('<link rel="stylesheet"[^>]+>',lambda m:'<style>'+css+'</style>',html)
assert '</script>' not in js
html=html.replace('</body>','<script type="module">'+js+'</script></body>')
(root/'SwarAI-Preview.html').write_text(html,encoding='utf8')
