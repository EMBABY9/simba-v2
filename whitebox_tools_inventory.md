# حصر شامل لأدوات WhiteboxTools

## إجمالي عدد الأدوات: 500+ أداة

---

## 1. أدوات إدارة النظام والمرافق الأساسية (System & Core Utilities)

### إعدادات النظام
- `set_whitebox_dir()` - تعيين مسار WhiteboxTools
- `set_working_dir()` - تعيين مجلد العمل
- `get_working_dir()` - الحصول على مجلد العمل
- `set_verbose_mode()` - تعيين الوضع التفصيلي
- `get_verbose_mode()` - الحصول على الوضع التفصيلي
- `set_default_callback()` - تعيين دالة الاستدعاء الافتراضية
- `set_compress_rasters()` - تعيين ضغط الراستر
- `get_compress_rasters()` - الحصول على إعداد ضغط الراستر
- `set_max_procs()` - تعيين الحد الأقصى للمعالجات
- `get_max_procs()` - الحصول على الحد الأقصى للمعالجات

### أدوات المساعدة والمعلومات
- `help()` - عرض المساعدة
- `license()` - عرض الترخيص
- `version()` - عرض الإصدار
- `tool_help()` - مساعدة أداة محددة
- `tool_parameters()` - معاملات الأداة
- `toolbox()` - صندوق الأدوات
- `view_code()` - عرض الكود
- `list_tools()` - قائمة الأدوات
- `install_wbt_extension()` - تثبيت إضافة
- `activate_license()` - تفعيل الترخيص

---

## 2. أدوات معالجة البيانات المتجهية (Vector Data Processing)

### تحويل البيانات
- `add_point_coordinates_to_table()` - إضافة إحداثيات النقاط للجدول
- `csv_points_to_vector()` - تحويل نقاط CSV إلى متجه
- `export_table_to_csv()` - تصدير الجدول إلى CSV
- `join_tables()` - ربط الجداول
- `merge_table_with_csv()` - دمج الجدول مع CSV
- `merge_vectors()` - دمج المتجهات
- `lines_to_polygons()` - تحويل الخطوط إلى مضلعات
- `polygons_to_lines()` - تحويل المضلعات إلى خطوط
- `raster_to_vector_lines()` - تحويل الراستر إلى خطوط متجهة
- `raster_to_vector_points()` - تحويل الراستر إلى نقاط متجهة
- `raster_to_vector_polygons()` - تحويل الراستر إلى مضلعات متجهة
- `vector_lines_to_raster()` - تحويل الخطوط المتجهة إلى راستر
- `vector_points_to_raster()` - تحويل النقاط المتجهة إلى راستر
- `vector_polygons_to_raster()` - تحويل المضلعات المتجهة إلى راستر

### تنظيف وإصلاح البيانات
- `clean_vector()` - تنظيف المتجه
- `fix_dangling_arcs()` - إصلاح الأقواس المعلقة
- `reinitialize_attribute_table()` - إعادة تهيئة جدول السمات
- `remove_polygon_holes()` - إزالة ثقوب المضلعات
- `multi_part_to_single_part()` - تحويل متعدد الأجزاء إلى جزء واحد
- `single_part_to_multi_part()` - تحويل جزء واحد إلى متعدد الأجزاء

### تحليل المتجهات
- `centroid()` - حساب المركز
- `centroid_vector()` - مركز المتجه
- `medoid()` - النقطة المركزية
- `minimum_bounding_box()` - الحد الأدنى للمربع المحيط
- `minimum_bounding_circle()` - الحد الأدنى للدائرة المحيطة
- `minimum_bounding_envelope()` - الحد الأدنى للمغلف المحيط
- `minimum_convex_hull()` - الحد الأدنى للغلاف المحدب
- `polygon_area()` - مساحة المضلع
- `polygon_perimeter()` - محيط المضلع
- `polygon_long_axis()` - المحور الطويل للمضلع
- `polygon_short_axis()` - المحور القصير للمضلع

### إنشاء الشبكات والهياكل
- `create_hexagonal_vector_grid()` - إنشاء شبكة سداسية متجهة
- `create_rectangular_vector_grid()` - إنشاء شبكة مستطيلة متجهة
- `construct_vector_tin()` - إنشاء TIN متجه
- `voronoi_diagram()` - مخطط فورونوي
- `vector_hex_binning()` - تجميع سداسي متجه

### معالجة المتجهات
- `dissolve()` - دمج العناصر
- `eliminate_coincident_points()` - إزالة النقاط المتطابقة
- `extend_vector_lines()` - تمديد خطوط المتجه
- `extract_nodes()` - استخراج العقد
- `smooth_vectors()` - تنعيم المتجهات
- `split_vector_lines()` - تقسيم خطوط المتجه

---

## 3. أدوات معالجة البيانات الراسترية (Raster Data Processing)

### تحويل البيانات
- `convert_nodata_to_zero()` - تحويل NoData إلى صفر
- `convert_raster_format()` - تحويل تنسيق الراستر
- `modify_no_data_value()` - تعديل قيمة NoData
- `new_raster_from_base()` - راستر جديد من الأساس
- `set_nodata_value()` - تعيين قيمة NoData
- `print_geo_tiff_tags()` - طباعة علامات GeoTIFF

### تحليل الراستر
- `aggregate_raster()` - تجميع الراستر
- `raster_area()` - مساحة الراستر
- `raster_perimeter()` - محيط الراستر
- `raster_cell_assignment()` - تعيين خلايا الراستر
- `filter_raster_features_by_area()` - تصفية ميزات الراستر حسب المساحة
- `remove_raster_polygon_holes()` - إزالة ثقوب المضلعات من الراستر

### إعادة التصنيف
- `reclass()` - إعادة التصنيف
- `reclass_equal_interval()` - إعادة التصنيف بفواصل متساوية
- `reclass_from_file()` - إعادة التصنيف من ملف

### تجميع البيانات
- `clump()` - تجميع العناصر المتجاورة

---

## 4. أدوات الاستيفاء والتحليل المكاني (Interpolation & Spatial Analysis)

### الاستيفاء
- `idw_interpolation()` - الاستيفاء بالمسافة العكسية الموزونة
- `natural_neighbour_interpolation()` - الاستيفاء بالجوار الطبيعي
- `nearest_neighbour_gridding()` - الاستيفاء بالجوار الأقرب
- `radial_basis_function_interpolation()` - الاستيفاء بدالة الأساس الشعاعية
- `tin_gridding()` - الاستيفاء بشبكة TIN

### التحليل المكاني
- `block_maximum_gridding()` - الاستيفاء بالحد الأقصى للكتل
- `block_minimum_gridding()` - الاستيفاء بالحد الأدنى للكتل
- `heat_map()` - خريطة الحرارة
- `layer_footprint()` - بصمة الطبقة

### تحليل المسافات
- `euclidean_distance()` - المسافة الإقليدية
- `euclidean_allocation()` - التوزيع الإقليدي
- `cost_distance()` - المسافة التكلفة
- `cost_allocation()` - التوزيع حسب التكلفة
- `cost_pathway()` - مسار التكلفة

---

## 5. أدوات التحليل الطوبوغرافي (Topographic Analysis)

### التحليل الأساسي
- `slope()` - حساب الميل
- `aspect()` - حساب الاتجاه
- `hillshade()` - التظليل التضاريسي
- `hypsometrically_tinted_hillshade()` - التظليل التدرجي الملون
- `multidirectional_hillshade()` - التظليل متعدد الاتجاهات

### الانحناءات
- `curvature()` - الانحناء العام
- `profile_curvature()` - انحناء الملف
- `plan_curvature()` - انحناء الخطة
- `tangential_curvature()` - الانحناء المماسي
- `mean_curvature()` - الانحناء المتوسط
- `gaussian_curvature()` - انحناء غاوس
- `total_curvature()` - الانحناء الكلي

### مؤشرات الطوبوغرافيا
- `roughness()` - الخشونة
- `ruggedness_index()` - مؤشر الخشونة
- `surface_area_ratio()` - نسبة مساحة السطح
- `shape_index()` - مؤشر الشكل
- `wetness_index()` - مؤشر الرطوبة
- `stream_power_index()` - مؤشر قوة المجرى
- `sediment_transport_index()` - مؤشر نقل الرواسب

### التحليل المتقدم
- `relative_topographic_position()` - الموقع الطوبوغرافي النسبي
- `dev_from_mean_elev()` - الانحراف عن متوسط الارتفاع
- `elev_percentile()` - النسبة المئوية للارتفاع
- `elev_relative_to_min_max()` - الارتفاع النسبي للحد الأدنى والأقصى
- `elev_relative_to_watershed_min_max()` - الارتفاع النسبي لحوض التصريف

---

## 6. أدوات التحليل الهيدرولوجي (Hydrological Analysis)

### تحليل التدفق الأساسي
- `d8_pointer()` - مؤشر التدفق D8  
- `d8_flow_accumulation()` - تراكم التدفق D8
- `d_inf_pointer()` - مؤشر التدفق D-infinity
- `d_inf_flow_accumulation()` - تراكم التدفق D-infinity
- `fd8_pointer()` - مؤشر التدفق FD8
- `fd8_flow_accumulation()` - تراكم التدفق FD8
- `rho8_pointer()` - مؤشر التدفق Rho8
- `rho8_flow_accumulation()` - تراكم التدفق Rho8

### معالجة المنخفضات
- `fill_depressions()` - ملء المنخفضات
- `fill_depressions_planchon_and_darboux()` - ملء المنخفضات بطريقة Planchon & Darboux
- `fill_depressions_wang_and_liu()` - ملء المنخفضات بطريقة Wang & Liu
- `breach_depressions()` - اختراق المنخفضات
- `breach_depressions_least_cost()` - اختراق المنخفضات بأقل تكلفة
- `fill_single_cell_pits()` - ملء الحفر أحادية الخلية
- `breach_single_cell_pits()` - اختراق الحفر أحادية الخلية

### شبكة المجاري المائية
- `extract_streams()` - استخراج المجاري المائية
- `stream_link_identifier()` - معرّف روابط المجاري
- `strahler_stream_order()` - ترتيب المجاري بطريقة ستراهر
- `hack_stream_order()` - ترتيب المجاري بطريقة هاك
- `horton_stream_order()` - ترتيب المجاري بطريقة هورتون
- `shreve_stream_magnitude()` - حجم المجرى بطريقة شريف
- `tributary_identifier()` - معرّف الروافد

### أحواض التصريف
- `basins()` - أحواض التصريف
- `watershed()` - مستجمعات المياه
- `subbasins()` - الأحواض الفرعية
- `isobasins()` - الأحواض المتساوية
- `strahler_order_basins()` - أحواض ترتيب ستراهر

### تحليل المجاري المتقدم
- `stream_link_class()` - تصنيف روابط المجاري
- `stream_link_length()` - طول رابط المجرى
- `stream_link_slope()` - ميل رابط المجرى
- `stream_slope_continuous()` - ميل المجرى المستمر
- `longest_flowpath()` - أطول مسار تدفق
- `distance_to_outlet()` - المسافة إلى المخرج
- `farthest_channel_head()` - أبعد رأس قناة
- `find_main_stem()` - العثور على الجذع الرئيسي

### تحليل التدفق المتقدم
- `average_flowpath_slope()` - متوسط ميل مسار التدفق
- `average_upslope_flowpath_length()` - متوسط طول مسار التدفق الصاعد
- `max_upslope_flowpath_length()` - الحد الأقصى لطول مسار التدفق الصاعد
- `downslope_flowpath_length()` - طول مسار التدفق الهابط
- `flow_length_diff()` - فرق طول التدفق
- `max_upslope_value()` - الحد الأقصى للقيمة الصاعدة
- `max_upslope_elev_change()` - الحد الأقصى لتغير الارتفاع الصاعد
- `min_downslope_elev_change()` - الحد الأدنى لتغير الارتفاع الهابط

### تحليل الهيدرولوجيا المتقدم
- `hydrologic_connectivity()` - الاتصال الهيدرولوجي
- `edge_contamination()` - تلوث الحواف
- `depth_in_sink()` - العمق في الحوض
- `depth_to_water()` - العمق إلى الماء
- `elevation_above_stream()` - الارتفاع فوق المجرى
- `elevation_above_stream_euclidean()` - الارتفاع فوق المجرى الإقليدي
- `downslope_distance_to_stream()` - المسافة الهابطة إلى المجرى
- `upslope_depression_storage()` - تخزين المنخفضات الصاعدة

---

## 7. أدوات معالجة الصور (Image Processing)

### المرشحات المكانية
- `gaussian_filter()` - مرشح غاوسي
- `median_filter()` - مرشح الوسيط
- `mean_filter()` - مرشح المتوسط
- `minimum_filter()` - مرشح الحد الأدنى
- `maximum_filter()` - مرشح الحد الأقصى
- `sobel_filter()` - مرشح سوبل
- `prewitt_filter()` - مرشح بريويت
- `laplacian_filter()` - مرشح لابلاس
- `emboss_filter()` - مرشح بارز
- `unsharp_masking()` - إزالة الضبابية

### تحسين الصور
- `histogram_equalization()` - تسوية الهستوجرام
- `histogram_matching()` - مطابقة الهستوجرام
- `gamma_correction()` - تصحيح جاما
- `contrast_stretch()` - تمديد التباين
- `balance_contrast_enhancement()` - تحسين التباين المتوازن

### تحليل الصور
- `canny_edge_detection()` - كشف الحواف بطريقة كاني
- `corner_detection()` - كشف الزوايا
- `line_detection_filter()` - مرشح كشف الخطوط
- `remove_spurs()` - إزالة النتوءات
- `line_thinning()` - ترقيق الخطوط

---

## 8. أدوات تحليل LiDAR

### تصفية البيانات
- `lidar_ground_point_filter()` - تصفية نقاط الأرض
- `lidar_remove_outliers()` - إزالة القيم الشاذة
- `lidar_remove_duplicates()` - إزالة التكرارات
- `lidar_thin()` - ترقيق البيانات
- `lidar_thin_high_density()` - ترقيق البيانات عالية الكثافة

### النماذج الرقمية
- `lidar_digital_surface_model()` - نموذج السطح الرقمي
- `lidar_contour()` - خطوط الكنتور
- `lidar_hillshade()` - التظليل التضاريسي
- `lidar_point_density()` - كثافة النقاط

### الاستيفاء
- `lidar_idw_interpolation()` - الاستيفاء بالمسافة العكسية الموزونة
- `lidar_nearest_neighbour_gridding()` - الاستيفاء بالجوار الأقرب
- `lidar_rbf_interpolation()` - الاستيفاء بدالة الأساس الشعاعية
- `lidar_tin_gridding()` - الاستيفاء بشبكة TIN
- `lidar_sibson_interpolation()` - الاستيفاء بطريقة سيبسون

### تحليل النقاط
- `lidar_point_return_analysis()` - تحليل عودة النقاط
- `lidar_point_stats()` - إحصائيات النقاط
- `lidar_histogram()` - الهستوجرام
- `lidar_info()` - معلومات البيانات

### التصنيف
- `classify_lidar()` - تصنيف البيانات
- `classify_buildings_in_lidar()` - تصنيف المباني
- `classify_overlap_points()` - تصنيف نقاط التداخل
- `lidar_classify_subset()` - تصنيف مجموعة فرعية

### التحليل المتقدم
- `individual_tree_detection()` - كشف الأشجار الفردية
- `lidar_rooftop_analysis()` - تحليل أسطح المباني
- `lidar_segmentation()` - تقسيم البيانات
- `normalize_lidar()` - تطبيع البيانات
- `height_above_ground()` - الارتفاع فوق الأرض

---

## 9. أدوات التعلم الآلي والتصنيف (Machine Learning & Classification)

### التصنيف
- `k_means_clustering()` - التجميع بطريقة K-means
- `modified_k_means_clustering()` - التجميع المعدل بطريقة K-means
- `random_forest_classification()` - التصنيف بالغابة العشوائية
- `svm_classification()` - التصنيف بدعم المتجهات
- `knn_classification()` - التصنيف بالجوار الأقرب
- `logistic_regression()` - الانحدار اللوجستي
- `min_dist_classification()` - التصنيف بالحد الأدنى للمسافة
- `parallelepiped_classification()` - التصنيف بالمتوازي المستطيلات

### الانحدار
- `random_forest_regression()` - الانحدار بالغابة العشوائية
- `svm_regression()` - الانحدار بدعم المتجهات
- `knn_regression()` - الانحدار بالجوار الأقرب

### تحليل البيانات
- `principal_component_analysis()` - تحليل المكونات الرئيسية
- `inverse_principal_component_analysis()` - تحليل المكونات الرئيسية العكسي
- `dbscan()` - تجميع DBSCAN
- `image_segmentation()` - تقسيم الصور
- `generalize_classified_raster()` - تعميم الراستر المصنف

---

## 10. أدوات الرياضيات والإحصاء (Mathematical & Statistical)

### العمليات الحسابية الأساسية
- `add()` - الجمع
- `subtract()` - الطرح
- `multiply()` - الضرب
- `divide()` - القسمة
- `power()` - الرفع للقوة
- `square()` - التربيع
- `square_root()` - الجذر التربيعي
- `absolute_value()` - القيمة المطلقة
- `negate()` - النفي

### الدوال المثلثية
- `sin()` - الجيب
- `cos()` - جيب التمام
- `tan()` - الظل
- `arc_sin()` - الجيب العكسي
- `arc_cos()` - جيب التمام العكسي
- `arc_tan()` - الظل العكسي

### الدوال اللوغاريتمية والأسية
- `ln()` - اللوغاريتم الطبيعي
- `log10()` - اللوغاريتم للأساس 10
- `log2()` - اللوغاريتم للأساس 2
- `exp()` - الدالة الأسية
- `exp2()` - الدالة الأسية للأساس 2

### الدوال الزائدية
- `sinh()` - الجيب الزائدي
- `cosh()` - جيب التمام الزائدي
- `tanh()` - الظل الزائدي
- `arsinh()` - الجيب الزائدي العكسي
- `arcosh()` - جيب التمام الزائدي العكسي
- `artanh()` - الظل الزائدي العكسي

### العمليات المنطقية
- `And()` - AND منطقي
- `Or()` - OR منطقي
- `Not()` - NOT منطقي
- `Xor()` - XOR منطقي

### المقارنات
- `equal_to()` - يساوي
- `not_equal_to()` - لا يساوي
- `greater_than()` - أكبر من
- `less_than()` - أقل من

### الإحصائيات
- `z_scores()` - Z-scores
- `quantiles()` - الكميات
- `kappa_index()` - مؤشر كابا
- `root_mean_square_error()` - جذر متوسط مربع الخطأ
- `paired_sample_t_test()` - اختبار t للعينات المزدوجة
- `wilcoxon_signed_rank_test()` - اختبار ويلكوكسون
- `ks_test_for_normality()` - اختبار كولموغوروف-سميرنوف

---

## 11. أدوات الزراعة (Agriculture)

### تحليل المحصول
- `yield_map()` - خريطة المحصول
- `yield_filter()` - تصفية بيانات المحصول
- `yield_normalization()` - تطبيع بيانات المحصول
- `recreate_pass_lines()` - إعادة إنشاء خطوط المرور
- `remove_field_edge_points()` - إزالة نقاط حواف الحقل
- `reconcile_multiple_headers()` - التوفيق بين العناوين المتعددة

---

## 12. أدوات تحليل الشبكات (Network Analysis)

### تحليل المجاري المتقدم
- `vector_stream_network_analysis()` - تحليل شبكة المجاري المتجهة
- `repair_stream_vector_topology()` - إصلاح طوبولوجيا مجاري المتجه
- `correct_stream_vector_direction()` - تصحيح اتجاه مجاري المتجه
- `split_vector_lines()` - تقسيم خطوط المتجه

---

## 13. أدوات تحليل التغير (Change Analysis)

- `change_vector_analysis()` - تحليل متجه التغير

---

## 14. أدوات تحليل الرؤية (Viewshed Analysis)

- `viewshed()` - تحليل الرؤية
- `visibility_index()` - مؤشر الرؤية
- `horizon_angle()` - زاوية الأفق
- `openness()` - الانفتاح
- `time_in_daylight()` - الوقت في ضوء النهار
- `shadow_image()` - صورة الظل
- `shadow_animation()` - رسوم متحركة للظل

---

## 15. أدوات تحليل التضاريس المتقدم (Advanced Terrain Analysis)

### التحليل متعدد المقاييس
- `multiscale_curvatures()` - الانحناءات متعددة المقاييس
- `multiscale_roughness()` - الخشونة متعددة المقاييس
- `multiscale_elevation_percentile()` - النسبة المئوية للارتفاع متعددة المقاييس
- `multiscale_std_dev_normals()` - الانحراف المعياري للمتجهات العادية متعددة المقاييس

### التحليل الطوبوغرافي المتقدم
- `geomorphons()` - الأشكال الجيومورفولوجية
- `pennock_landform_class()` - تصنيف أشكال الأرض لبنوك
- `topographic_position_animation()` - رسوم متحركة للموقع الطوبوغرافي
- `topo_render()` - عرض التضاريس

---

## ملاحظات مهمة:

1. **إجمالي عدد الأدوات**: أكثر من 500 أداة
2. **التصنيف**: تم تصنيف الأدوات حسب الوظيفة والمجال
3. **التوافق**: جميع الأدوات متوافقة مع Python
4. **الاستخدام**: يمكن استخدام الأدوات منفردة أو في سير عمل متكامل
5. **التوثيق**: كل أداة لها توثيق شامل ومعاملات واضحة

هذا الحصر يشمل جميع الأدوات المتاحة في WhiteboxTools ويوفر مرجعاً شاملاً للمستخدمين والباحثين في مجال التحليل المكاني والهيدرولوجي. 