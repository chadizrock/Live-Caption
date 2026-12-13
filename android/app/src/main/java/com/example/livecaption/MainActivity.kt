package com.example.livecaption

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat

class MainActivity : AppCompatActivity() {

    private lateinit var serverInput: EditText
    private lateinit var srcInput: EditText
    private lateinit var tgtInput: EditText

    private val permLauncher =
        registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
            askCapture()
        }

    private val captureLauncher =
        registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { r ->
            val data = r.data
            if (r.resultCode == Activity.RESULT_OK && data != null) {
                launchService(r.resultCode, data)
            } else {
                Toast.makeText(this, "Audio capture permission was denied", Toast.LENGTH_LONG).show()
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val prefs = getSharedPreferences("cfg", MODE_PRIVATE)

        fun field(hint: String, value: String) = EditText(this).apply {
            this.hint = hint
            setText(value)
            setSingleLine()
        }
        serverInput = field("PC address, e.g. 192.168.1.20:8765", prefs.getString("server", "") ?: "")
        srcInput = field("Spoken language code (auto, ko, ja, zh, en ...)", prefs.getString("src", "auto") ?: "auto")
        tgtInput = field("Show captions in (en, es, tl, ...)", prefs.getString("tgt", "en") ?: "en")

        val start = Button(this).apply {
            text = "Start captions"
            setOnClickListener { onStartClicked() }
        }
        val stop = Button(this).apply {
            text = "Stop"
            setOnClickListener {
                startService(Intent(this@MainActivity, CaptionService::class.java)
                    .setAction(CaptionService.ACTION_STOP))
            }
        }
        val help = TextView(this).apply {
            text = "1. Run server.py on your PC (same Wi-Fi) and type the address it prints.\n" +
                "2. Press Start, allow the permissions, then play a video in any app.\n" +
                "Long-press the caption bar (or use the notification) to stop."
            setPadding(0, 32, 0, 0)
        }

        setContentView(LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(48, 96, 48, 48)
            addView(serverInput); addView(srcInput); addView(tgtInput)
            addView(start); addView(stop); addView(help)
        })
    }

    private fun onStartClicked() {
        if (serverInput.text.isBlank()) {
            Toast.makeText(this, "Enter the PC address first", Toast.LENGTH_SHORT).show()
            return
        }
        if (!Settings.canDrawOverlays(this)) {
            startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:$packageName")))
            Toast.makeText(this, "Allow \"Display over other apps\", then press Start again", Toast.LENGTH_LONG).show()
            return
        }
        getSharedPreferences("cfg", MODE_PRIVATE).edit()
            .putString("server", serverInput.text.toString().trim())
            .putString("src", srcInput.text.toString().trim())
            .putString("tgt", tgtInput.text.toString().trim())
            .apply()

        val needed = mutableListOf(Manifest.permission.RECORD_AUDIO)
        if (Build.VERSION.SDK_INT >= 33) needed += Manifest.permission.POST_NOTIFICATIONS
        permLauncher.launch(needed.toTypedArray())
    }

    private fun askCapture() {
        val mpm = getSystemService(MediaProjectionManager::class.java)
        captureLauncher.launch(mpm.createScreenCaptureIntent())
    }

    private fun launchService(resultCode: Int, data: Intent) {
        val intent = Intent(this, CaptionService::class.java).apply {
            putExtra("resultCode", resultCode)
            putExtra("data", data)
            putExtra("server", serverInput.text.toString().trim())
            putExtra("src", srcInput.text.toString().trim().ifEmpty { "auto" })
            putExtra("tgt", tgtInput.text.toString().trim().ifEmpty { "en" })
        }
        ContextCompat.startForegroundService(this, intent)
    }
}
