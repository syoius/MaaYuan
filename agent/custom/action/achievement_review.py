"""Display a single local review. No account credentials enter the dialog."""
import json
import os
from pathlib import Path
import subprocess


_DIALOG = r"""
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [Text.Encoding]::UTF8
$items = ConvertFrom-Json -InputObject ([Console]::In.ReadToEnd())
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[Windows.Forms.Application]::EnableVisualStyles()
$form = New-Object Windows.Forms.Form
$form.Text = 'MaaYuan · 成就核对'
$form.StartPosition = 'CenterScreen'
$form.Font = New-Object Drawing.Font('Microsoft YaHei UI', 10)
$form.AutoScaleMode = 'Dpi'
$form.ClientSize = New-Object Drawing.Size(900,520)
$form.MinimumSize = New-Object Drawing.Size(720,410)
$hint = New-Object Windows.Forms.Label
$hint.Dock = 'Top'
$hint.Height = 76
$hint.Padding = New-Object Windows.Forms.Padding(14,10,8,0)
$hint.Text = "游戏显示未完成，共有 $($items.Count) 项与 YuanHub 不一致。只勾选要改为未完成的成就。" + [Environment]::NewLine + "勾选并确认后会清除原完成日期，保留进度、收藏和备注。未勾选的成就保持原样。"
$grid = New-Object Windows.Forms.DataGridView
$grid.Dock = 'Fill'
$grid.AllowUserToAddRows = $false
$grid.AllowUserToDeleteRows = $false
$grid.RowHeadersVisible = $false
$grid.AutoSizeRowsMode = 'AllCells'
$grid.DefaultCellStyle.WrapMode = 'True'
$grid.BackgroundColor = [Drawing.Color]::White
$grid.ColumnHeadersHeightSizeMode = 'AutoSize'
$grid.EditMode = 'EditOnEnter'
$check = New-Object Windows.Forms.DataGridViewCheckBoxColumn
$check.HeaderText = '更改'
$check.Width = 62
[void]$grid.Columns.Add($check)
foreach ($key in '板块','成就名称','YuanHub','达成条件') {
    $col = New-Object Windows.Forms.DataGridViewTextBoxColumn
    $col.HeaderText = $key
    $col.ReadOnly = $true
    $col.SortMode = 'NotSortable'
    $col.Width = 108
    if ($key -eq '成就名称') { $col.Width = 210 }
    if ($key -eq '达成条件') { $col.AutoSizeMode = 'Fill' }
    [void]$grid.Columns.Add($col)
}
foreach ($item in $items) {
    [void]$grid.Rows.Add([object[]]@($false,$item.section,$item.name,$item.state,$item.condition))
}
$bar = New-Object Windows.Forms.FlowLayoutPanel
$bar.Dock = 'Bottom'
$bar.Height = 62
$bar.Padding = New-Object Windows.Forms.Padding(8)
$bar.FlowDirection = 'RightToLeft'
$ok = New-Object Windows.Forms.Button
$ok.Text = '将所选项改为未完成'
$ok.Size = New-Object Drawing.Size(235,38)
$ok.Enabled = $false
$ok.DialogResult = 'OK'
$cancel = New-Object Windows.Forms.Button
$cancel.Text = '全部保留'
$cancel.Size = New-Object Drawing.Size(130,38)
$cancel.DialogResult = 'Cancel'
$form.CancelButton = $cancel
$bar.Controls.Add($ok)
$bar.Controls.Add($cancel)
$form.Controls.Add($grid)
$form.Controls.Add($hint)
$form.Controls.Add($bar)
function SelectedIndices {
    foreach ($row in $grid.Rows) {
        if ($row.Cells[0].Value -eq $true) { $row.Index }
    }
}
$grid.add_CurrentCellDirtyStateChanged({
    if ($grid.IsCurrentCellDirty) { [void]$grid.CommitEdit('Commit') }
})
$grid.add_CellValueChanged({
    $count = @(SelectedIndices).Count
    $ok.Enabled = $count -gt 0
    $ok.Text = "将所选 $count 项改为未完成"
})
$form.add_Shown({ $form.Activate() })
if ($form.ShowDialog() -eq 'OK') {
    [Console]::Write((ConvertTo-Json -Compress -InputObject @(SelectedIndices)))
}
$form.Dispose()
"""


def choose_changes(items):
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    result = subprocess.run(
        [str(shell), "-NoProfile", "-NonInteractive", "-STA", "-Command", _DIALOG],
        input=json.dumps(items, ensure_ascii=False).encode("utf-8"),
        capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW, check=True,
    )
    selected = json.loads(result.stdout or b"[]")
    if not isinstance(selected, list) or any(type(i) is not int or not 0 <= i < len(items) for i in selected):
        raise ValueError("核对结果无效")
    return selected
