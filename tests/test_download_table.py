from scripts.sync_downloads import download_table


def release(main):
    names=[f'SurfaceRxyZxyAnalyzer_Setup_V{main}.exe',
           'SurfaceAnalyzer_GenericPlaneFitExtension_Setup_V1.6.4.exe',
           'SurfaceAnalyzer_VigImageExtension_Setup_V1.5.0.exe',
           'SurfaceAnalyzer_SensofarPLUX_Setup_V1.0.0.exe']
    return dict(draft=False,prerelease=False,published_at='2026-12-12',
                assets=[dict(name=n,state='uploaded',browser_download_url='https://example.com/'+n) for n in names])


def test_legacy_downloads_keep_optional_installers():
    old=release('5.1.8')
    text=download_table(old,[old])
    assert 'GenericPlaneFitExtension_Setup' in text
    assert 'SensofarPLUX_Setup' in text


def test_integrated_downloads_do_not_recommend_old_builtin_extensions():
    new=release('5.1.9')
    text=download_table(new,[new,release('5.1.8')])
    assert 'GenericPlaneFitExtension_Setup' not in text
    assert 'SensofarPLUX_Setup' not in text
    assert 'VigImageExtension_Setup' in text and '内置' in text
