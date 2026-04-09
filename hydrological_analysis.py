import whitebox
import os
import rasterio
import numpy as np
import geopandas as gpd
import glob

def run_hydrological_analysis(original_dem_path):
    # --- إعدادات المسار الديناميكية ---
    # المسار الكامل لملف DEM الأصلي
    # المسار الكامل لملف whitebox_tools.exe
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_directory = os.path.join(base_dir, "hy_output")
    whitebox_tools_exe_path = os.path.join(base_dir, "WhiteboxTools_win_amd64", "WhiteboxTools_win_amd64", "WBT", "whitebox_tools.exe")
    # --- تهيئة WhiteboxTools ---
    wb = whitebox.WhiteboxTools()
    wb.whitebox_path = os.path.dirname(whitebox_tools_exe_path)
    os.makedirs(output_directory, exist_ok=True)
    wb.set_working_dir(output_directory)

    print("بدء التحليل الهيدرولوجي...")

    # 0. معالجة المنخفضات (Fill Depressions)
    filled_dem = os.path.join(output_directory, "filled_dem.tif")
    print("\nالخطوة 0: معالجة المنخفضات (Fill Depressions)...")
    try:
        wb.fill_depressions(dem=original_dem_path, output=filled_dem)
        print(f"   تم حفظ DEM المعالج في: {filled_dem}")
    except Exception as e:
        print(f"   خطأ في خطوة معالجة المنخفضات: {e}")
        return None, f"error in fill depressions: {str(e)}"
    # 1. حساب اتجاه الجريان (Flow Direction) - D8 Pointer
    flow_direction_raster = os.path.join(output_directory, "d8_flow_direction.tif")
    print("\nالخطوة 1: حساب اتجاه الجريان (D8 Flow Direction)...")
    try:
        wb.d8_pointer(dem=filled_dem, output=flow_direction_raster)
        print(f"   تم حفظ اتجاه الجريان في: {flow_direction_raster}")
    except Exception as e:
        print(f"   خطأ في خطوة اتجاه الجريان: {e}")
        return None, f"error in flow direction: {str(e)}"

    # 2. حساب تراكم الجريان (Flow Accumulation) - D8 Flow Accumulation
    flow_accumulation_raster = os.path.join(output_directory, "d8_flow_accumulation.tif")
    print("\nالخطوة 2: حساب تراكم الجريان (D8 Flow Accumulation)...")
    try:
        wb.d8_flow_accumulation(filled_dem, output=flow_accumulation_raster, out_type="cells")
        print(f"   تم حفظ تراكم الجريان في: {flow_accumulation_raster}")
        # حساب وطباعة أعلى قيمة تراكم
        print("\n--- إحصائيات تراكم الجريان ---")
        stats = wb.raster_summary_stats(i=flow_accumulation_raster)
        print(stats)
        if isinstance(stats, str):
            for line in stats.splitlines():
                if "Maximum:" in line:
                    max_acc = float(line.split(":")[1].strip())
                    print(f"أعلى قيمة تراكم موجودة في الملف: {max_acc}")
                    break
        else:
            print("تحذير: لم يتم إرجاع إحصائيات نصية من الأداة.")
    except Exception as e:
        print(f"   خطأ في خطوة تراكم الجريان: {e}")
        return None, f"error in flow accumulation: {str(e)}"
    # 3. استخراج شبكة المجاري المائية (Extract Streams)
    flow_threshold = 2000 # جرب قيمة متوسطة بناءً على الإحصائيات
    stream_network_raster = os.path.join(output_directory, "stream_network_raster.tif")
    print(f"\nالخطوة 3: استخراج شبكة المجاري المائية بعتبة {flow_threshold}...")
    try:
        wb.extract_streams(flow_accum=flow_accumulation_raster, output=stream_network_raster, threshold=flow_threshold)
        print(f"   تم حفظ راستر شبكة المجاري في: {stream_network_raster}")
    except Exception as e:
        print(f"   خطأ في خطوة استخراج المجاري: {e}")
        return None, f"error in stream extraction: {str(e)}"

    # 4. حساب ترتيب المجاري المائية (Stream Order)
    stream_order_raster = os.path.join(output_directory, "strahler_stream_order.tif")
    print("\nالخطوة 4: حساب ترتيب المجاري المائية (Strahler Stream Order)...")
    try:
        wb.strahler_stream_order(d8_pntr=flow_direction_raster, streams=stream_network_raster, output=stream_order_raster)
        print(f"   تم حفظ ترتيب المجاري في: {stream_order_raster}")
    except Exception as e:
        print(f"   خطأ في خطوة حساب ترتيب المجاري: {e}")
        return None, f"error in stream order: {str(e)}"

    # 5. تحويل شبكة المجاري إلى فيكتور (Stream to Feature)
    stream_lines_shapefile = os.path.join(output_directory, "stream_lines.shp")
    print("\nالخطوة 5: تحويل المجاري إلى فيكتور (Stream to Feature)...")
    try:
        wb.raster_streams_to_vector(
            d8_pntr=flow_direction_raster,
            streams=stream_network_raster,
            output=stream_lines_shapefile
        )
        print(f"   تم حفظ خطوط المجاري الفيكتور في: {stream_lines_shapefile}")
    except Exception as e:
        print(f"   خطأ في خطوة تحويل المجاري إلى فيكتور: {e}")
        return None, f"error in stream to vector: {str(e)}"

    print("\nاكتمل التحليل الهيدرولوجي بنجاح!")
    print(f"جميع المخرجات محفوظة في المجلد: {output_directory}") 

    # مثال: تحويل أي ملف راستر (مثلاً filled_dem) إلى numpy array
    raster_path = filled_dem  # يمكنك تغيير المسار لأي ملف ناتج آخر
    with rasterio.open(raster_path) as src:
        arr = src.read(1)  # band 1 فقط، أو src.read() لكل الباندات
    print(f"تم تحويل {raster_path} إلى numpy array. شكل المصفوفة:", arr.shape)
    # الآن arr هو numpy array ويمكنك استخدامه في أي معالجة عددية

    # تحويل الشيب فايل الناتج إلى GeoJSON باستخدام geopandas
    geojson_path = os.path.splitext(stream_lines_shapefile)[0] + ".geojson"
    try:
        gdf = gpd.read_file(stream_lines_shapefile)

        # الحصول على النظام الإحداثي من ملف DEM الأصلي
        with rasterio.open(original_dem_path) as src:
            dem_crs = src.crs

        # تعيين النظام الإحداثي إذا لم يكن موجوداً
        if gdf.crs is None:
            print(f"تعيين النظام الإحداثي من DEM: {dem_crs}")
            gdf.crs = dem_crs

        # التأكد من أن النظام الإحداثي هو EPSG:4326 للعرض على الخريطة
        if gdf.crs != 'EPSG:4326':
            print(f"إعادة إسقاط النظام الإحداثي من {gdf.crs} إلى EPSG:4326")
            gdf = gdf.to_crs('EPSG:4326')

        # طباعة حدود البيانات للتحقق من صحة الإحداثيات
        print(f"حدود البيانات: {gdf.total_bounds}")
        print(f"عدد المعالم: {len(gdf)}")

        gdf.to_file(geojson_path, driver="GeoJSON")
        print(f"تم تحويل الشيب فايل إلى GeoJSON: {geojson_path}")

        # قراءة محتوى GeoJSON وإرجاعه
        with open(geojson_path, 'r', encoding='utf-8') as f:
            geojson_content = f.read()

        # إرجاع النتائج
        return geojson_content, "success"
    except Exception as e:
        print(f"خطأ في تحويل الشيب فايل إلى GeoJSON: {e}")
        return None, f"error: {str(e)}"


if __name__ == "__main__":
    dem_files = glob.glob("dem_file/*.tif")
    if dem_files:
        first_dem = dem_files[0]
        print(f"سيتم تشغيل التحليل على أول ملف DEM: {first_dem}")
        run_hydrological_analysis(first_dem)
    else:
        print("لا يوجد ملفات DEM في مجلد dem_file.")
