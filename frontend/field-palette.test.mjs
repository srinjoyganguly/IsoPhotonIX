import test from 'node:test';
import assert from 'node:assert/strict';
import {fieldBounds,fieldColor,paletteFor} from './src/fieldPalette.ts';

test('real vectors, forward power, magnitudes and wrapped phases choose the appropriate scales',()=>{
  assert.deepEqual(['Ex_real','Dy_imag','power_x','Ex_abs','epsilon','intensity','Hz_phase'].map(paletteFor),
      ['diverging','diverging','diverging','sequential','sequential','sequential','cyclic']);
  assert.deepEqual(fieldBounds('diverging',-.5,.1),[-.5,.5]);
  assert.deepEqual(fieldBounds('diverging',-.5,.1,2),[-2,2]);
  assert.deepEqual(fieldBounds('sequential',2.1,12),[2.1,12]);
  assert.deepEqual(fieldBounds('sequential',2.1,12,20),[0,20]);
  assert.deepEqual(fieldBounds('cyclic',null,null),[-Math.PI,Math.PI]);
  assert.deepEqual(fieldColor('cyclic',0),fieldColor('cyclic',1));
});
test('sequential luminance increases and diverging zero has a neutral centre',()=>{
  function luminance(rgb){
    const [r,g,b]=rgb.map(x=>x/255).map(x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4);
    return .2126*r+.7152*g+.0722*b;
  }
  const levels=Array.from({length:33},(_,i)=>luminance(fieldColor('sequential',i/32)));
  for(let i=1;i<levels.length;i++)assert.ok(levels[i]>levels[i-1]);
  const rgb=fieldColor('diverging',.5);assert.ok(Math.max(...rgb)-Math.min(...rgb)<=1);
  for(const edge of [0,1])assert.ok(luminance(fieldColor('diverging',edge))<luminance(rgb)/4);
});
