// Render equation images for the Word report using the document runtime.
const fs = require('node:fs');
const path = require('node:path');
const sharp = require('sharp');
const { mathjax } = require('mathjax-full/js/mathjax.js');
const { TeX } = require('mathjax-full/js/input/tex.js');
const { SVG } = require('mathjax-full/js/output/svg.js');
const { liteAdaptor } = require('mathjax-full/js/adaptors/liteAdaptor.js');
const { RegisterHTMLHandler } = require('mathjax-full/js/handlers/html.js');
const { AllPackages } = require('mathjax-full/js/input/tex/AllPackages.js');
const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
const document = mathjax.document('', {InputJax:new TeX({packages:AllPackages}), OutputJax:new SVG({fontCache:'local'})});
async function main() {
  const [input, output] = process.argv.slice(2);
  fs.mkdirSync(output, {recursive:true});
  const metadata = {};
  for (const [id, title, latex] of JSON.parse(fs.readFileSync(input,'utf8'))) {
    const html = adaptor.outerHTML(document.convert(latex,{display:true}));
    if (html.includes('data-mjx-error')) throw new Error(`${id}: equation parse failed`);
    let svg = html.slice(html.indexOf('<svg'), html.lastIndexOf('</svg>')+6);
    if (!svg.includes('xmlns=')) svg = svg.replace('<svg ', '<svg xmlns="http://www.w3.org/2000/svg" ');
    svg = svg.replace(/(width|height)="([0-9.]+)(ex|em)"/g, (_,a,n)=>`${a}="${Number(n)*8.5}px"`);
    svg = svg.replace(/currentColor/g,'#000000');
    const result = await sharp(Buffer.from(svg),{density:300}).png().toFile(path.join(output,`${id}.png`));
    // MathJax base glyph size is about 16 px. Insertion at 400 effective dpi
    // makes equations approximately 12 pt without stretching their aspect ratio.
    metadata[id]={width:result.width,height:result.height,alt:`${title}: ${latex}`};
  }
  fs.writeFileSync(path.join(output,'sizes.json'),JSON.stringify(metadata,null,2));
  console.log(`Rendered ${Object.keys(metadata).length} equations`);
}
main().catch(e=>{console.error(e);process.exit(1)});
