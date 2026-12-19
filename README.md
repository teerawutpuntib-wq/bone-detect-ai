---
title: Bone Detect AI
emoji: 🦴
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Bone Detect AI

ระบบตรวจจับและวิเคราะห์รอยกระดูกหักจากภาพเอกซเรย์ (X-Ray) ด้วย FastAPI + Ultralytics YOLO พร้อมระบบผู้ใช้งาน โปรไฟล์และอวตาร์การ์ตูน หน้าตั้งค่าธีม/ภาษา ระบบเพื่อน แชทและแชร์ผลตรวจ แดชบอร์ดผู้ดูแลระบบ และเครื่องมือช่วยอ่านภาพรังสีวิทยา

## Features
- **YOLO Fracture Detection (`POST /predict`)**: ตรวจจับตำแหน่งรอยกระดูกหักพร้อมพิกัด Bounding Box (`xyxy`), ค่าความมั่นใจ (`confidence`) และภาพผลลัพธ์ Base64
- **Interactive Radiographic Viewer**: ซูม ลากเลื่อน (รองรับมือถือ Pinch-to-Zoom), กลับสี (Invert), เพิ่มความคมชัด (Sharpness), ปรับแสงสว่าง/คอนทราสต์ (Brightness & Contrast), และสกัดเส้นขอบกระดูก (Bone Edge Outline)
- **User Profile & Cartoon Avatars**: หน้าปรับแต่งโปรไฟล์ ข้อมูลส่วนตัว เพศ อัปโหลดรูป หรือเลือกอวตาร์การ์ตูน 12 แบบ
- **General Settings**: ธีมสว่าง / ธีมมืด (Dark Mode) / ธีมคริสต์มาส (พร้อมหิมะตก), ปรับขนาดตัวอักษร 4 ระดับ, สลับภาษาไทย/อังกฤษ และตั้งค่าการแสดงผล
- **Account IDs, Friends & Chat**: สร้าง Account ID (`BD-XXXXXX`) ให้ทุกบัญชี ค้นหาเพื่อน ส่งข้อความ และแชร์ผลการตรวจ X-ray ให้เพื่อนได้ทันที
- **Admin Control Dashboard**: ระบบลงทะเบียน/เข้าสู่ระบบ ประวัติการวิเคราะห์ส่วนตัว และหน้าแดชบอร์ดผู้ดูแลระบบ
