# Writes a Windows icon with the usual sizes from one square picture. Used by KYTY_APP_ICON.
param([Parameter(Mandatory)][string]$Source, [Parameter(Mandatory)][string]$Target)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing

$picture = [System.Drawing.Image]::FromFile($Source)
$images = foreach ($size in 16, 20, 24, 32, 40, 48, 64, 128, 256) {
	$bitmap = New-Object System.Drawing.Bitmap $size, $size
	$graphics = [System.Drawing.Graphics]::FromImage($bitmap)
	$graphics.InterpolationMode = 'HighQualityBicubic'
	$graphics.PixelOffsetMode = 'HighQuality'
	# Without this the edges blend with an empty border.
	$attributes = New-Object System.Drawing.Imaging.ImageAttributes
	$attributes.SetWrapMode('TileFlipXY')
	$area = New-Object System.Drawing.Rectangle 0, 0, $size, $size
	$graphics.DrawImage($picture, $area, 0, 0, $picture.Width, $picture.Height, 'Pixel', $attributes)
	$png = New-Object System.IO.MemoryStream
	$bitmap.Save($png, [System.Drawing.Imaging.ImageFormat]::Png)
	[pscustomobject]@{ Size = $size; Bytes = $png.ToArray() }
}

$icon = New-Object System.IO.MemoryStream
$writer = New-Object System.IO.BinaryWriter $icon
$writer.Write([uint16]0); $writer.Write([uint16]1); $writer.Write([uint16]$images.Count)
$offset = 6 + 16 * $images.Count
foreach ($image in $images) {
	$side = [byte]($image.Size % 256) # 0 stands for 256.
	$writer.Write($side); $writer.Write($side); $writer.Write([uint16]0)
	$writer.Write([uint16]1); $writer.Write([uint16]32)
	$writer.Write([uint32]$image.Bytes.Length); $writer.Write([uint32]$offset)
	$offset += $image.Bytes.Length
}
foreach ($image in $images) { $writer.Write([byte[]]$image.Bytes) }
[System.IO.File]::WriteAllBytes($Target, $icon.ToArray())
