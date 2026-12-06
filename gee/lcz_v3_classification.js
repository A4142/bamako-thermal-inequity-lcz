// LCZ classification v3 – Bamako (KONATE Adama, revision December 2026)
// Run once per year: set YEAR and paste the site list of that year as S
// (S_<YEAR>.json: [lon, lat, class code, set] ; set 0 = training, 1 = validation).
// Class codes: 1=LCZ3 2=LCZ3_7 3=LCZ5 4=LCZ5_6 5=LCZ6 6=LCZ7 7=LCZ9 8=LCZ10 9=A 10=B 11=C 12=D 13=E 14=F 15=G 16=LCZ7_F
// var S = [...];
var YEAR=2018;
var aoi=ee.Geometry.Rectangle([595619.0719,1379880.4507,624726.6778,1407782.8375],'EPSG:32629',false);
function prep(img){var qa=img.select('QA_PIXEL');var m=qa.bitwiseAnd(1<<3).eq(0).and(qa.bitwiseAnd(1<<4).eq(0)).and(qa.bitwiseAnd(1<<1).eq(0));
 var sr=img.select(['SR_B2','SR_B3','SR_B4','SR_B5','SR_B6','SR_B7']).multiply(0.0000275).add(-0.2).rename(['B','G','R','N','S1','S2']);
 var st=img.select('ST_B10').multiply(0.00341802).add(149.0).subtract(273.15).rename('ST');
 var ndvi=sr.normalizedDifference(['N','R']).rename('NDVI');var ndbi=sr.normalizedDifference(['S1','N']).rename('NDBI');
 var mndwi=sr.normalizedDifference(['G','S1']).rename('MNDWI');
 var bsi=sr.expression('((S1+R)-(N+B))/((S1+R)+(N+B))',{S1:sr.select('S1'),R:sr.select('R'),N:sr.select('N'),B:sr.select('B')}).rename('BSI');
 return sr.addBands([st,ndvi,ndbi,mndwi,bsi]).updateMask(m).copyProperties(img,['system:time_start']);}
var col=ee.ImageCollection('LANDSAT/LC08/C02/T1_L2').merge(ee.ImageCollection('LANDSAT/LC09/C02/T1_L2'))
 .filterBounds(aoi).filterDate(YEAR+'-01-01',(YEAR+1)+'-01-01').filter(ee.Filter.lt('CLOUD_COVER',60)).map(prep);
print('Scenes',col.size());
var med=col.median();
var SB=['NDVI','NDBI','MNDWI','BSI','ST','S1','S2'];
var dry=col.filter(ee.Filter.calendarRange(11,4,'month')).median().select(SB).unmask(med.select(SB)).rename(SB.map(function(b){return b+'_d';}));
var wet=col.filter(ee.Filter.calendarRange(7,10,'month')).median().select(SB).unmask(med.select(SB)).rename(SB.map(function(b){return b+'_w';}));
var p=col.select(['NDVI','NDBI','MNDWI','BSI']).reduce(ee.Reducer.percentile([10,90]));
var tex=med.select('N').multiply(10000).toInt32().glcmTexture({size:2}).select(['N_contrast','N_var','N_ent']);
var base=med.select(['NDVI','NDBI','BSI','MNDWI','ST','N']);
var f1=base.reduceNeighborhood({reducer:ee.Reducer.mean().combine(ee.Reducer.stdDev(),'',true),kernel:ee.Kernel.circle(60,'meters')});
var f2=base.reduceNeighborhood({reducer:ee.Reducer.mean().combine(ee.Reducer.stdDev(),'',true),kernel:ee.Kernel.circle(150,'meters')}).rename(f1.bandNames().map(function(b){return ee.String(b).cat('_150');}));
var feat=med.addBands(dry).addBands(wet).addBands(p).addBands(tex).addBands(f1).addBands(f2).clip(aoi);
var bands=feat.bandNames();
var fc=ee.FeatureCollection(S.map(function(s){return ee.Feature(ee.Geometry.Point([s[0],s[1]]).buffer(75).bounds(),{cls:s[2],set:s[3]});}));
var tr=fc.filter(ee.Filter.eq('set',0)), va=fc.filter(ee.Filter.eq('set',1));
var trS=feat.sampleRegions({collection:tr,properties:['cls'],scale:30,tileScale:4});
var vaS=feat.sampleRegions({collection:va,properties:['cls'],scale:30,tileScale:4});
// balanced sampling: at most 700 training pixels per class
var CAP=700;var trB=ee.FeatureCollection(trS.aggregate_array('cls').distinct().map(function(c){return trS.filter(ee.Filter.eq('cls',c)).randomColumn('r',42).sort('r').limit(CAP);})).flatten();
var rf=ee.Classifier.smileRandomForest({numberOfTrees:300,seed:42}).train({features:trB,classProperty:'cls',inputProperties:bands});
var cl=feat.classify(rf).toByte().rename('LCZ');
var cm=vaS.classify(rf).errorMatrix('cls','classification');
print('OA',cm.accuracy(),'kappa',cm.kappa(),cm);
var reg=ee.Geometry.Rectangle([-8.1201,12.4808,-7.8511,12.7321]);
Export.image.toDrive({image:cl,description:'LCZ_'+YEAR+'_v3',region:reg,crs:'EPSG:32629',scale:30});
Map.centerObject(aoi,11);
Map.addLayer(cl,{min:1,max:16,palette:['8c0000','d10000','ff6600','ffbb44','ffcc66','fae6a0','bbbbbb','555555','006a00','00aa00','648525','b9db79','000000','fbf7ae','6a6aff','e07a1f']},'LCZ '+YEAR);
