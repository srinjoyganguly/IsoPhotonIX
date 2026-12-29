/** Verify the specified rendered text on solid, opaque Studio panels. */
const assert = require('node:assert/strict');
module.exports = async function checkContrast(page, selectors) {
  const checks=await page.evaluate(selectors=>{
    const luminance=rgb=>{
      const [r,g,b]=rgb.match(/[\d.]+/g).slice(0,3).map(Number).map(n=>n/255)
        .map(v=>v<=.04045?v/12.92:((v+.055)/1.055)**2.4);
      return .2126*r+.7152*g+.0722*b;
    };
    return selectors.map(selector=>{
      const node=document.querySelector(selector);
      if(!node||!node.getClientRects().length)throw Error('Missing '+selector);
      let parent=node;
      while(parent&&getComputedStyle(parent).backgroundColor==='rgba(0, 0, 0, 0)')parent=parent.parentElement;
      if(!parent)throw Error('No panel for '+selector);
      const bg=getComputedStyle(parent).backgroundColor,fg=getComputedStyle(node).color;
      if(!bg.startsWith('rgb(')||!fg.startsWith('rgb('))throw Error('Translucent panel for '+selector);
      const a=luminance(fg),b=luminance(bg);
      return {selector,fg,bg,ratio:(Math.max(a,b)+.05)/(Math.min(a,b)+.05)};
    });
  },selectors);
  for(const check of checks)assert.ok(check.ratio>=4.5,JSON.stringify(check));
  console.log('Lowest text contrast across '+checks.length+' controls: '+Math.min(...checks.map(c=>c.ratio)).toFixed(2));
};
